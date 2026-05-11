#include "BallLocator.hpp"
#include "BBoxUtils.hpp"
#include "CameraMovementEstimator.hpp"
#include "DetectionFilters.hpp"
#include "HeatmapAccumulator.hpp"
#include "MatchVideoRenderer.hpp"
#include "MetricsExporter.hpp"
#include "PlayerBallAssigner.hpp"
#include "RefereeValidator.hpp"
#include "SimpleTracker.hpp"
#include "SpeedAndDistanceEstimator.hpp"
#include "TeamColorAssigner.hpp"
#include "TeamTacticalAnalyzer.hpp"
#include "ViewTransformer.hpp"
#include "YoloOnnxDetector.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

struct Config {
    std::string input = "input/input.mp4";
    std::string output = "output/output.avi";
    std::string csv = "output/data.csv";
    std::string model = "models/yolov8n.onnx";
    std::string homography = "calibration/homography.yml";
    float conf = 0.08f;
    int maxFrames = 0;
    bool noUi = false;
};

Config parseArgs(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string key = argv[i];
        std::string value = argv[i + 1];
        if (key == "--input") cfg.input = value;
        else if (key == "--output") cfg.output = value;
        else if (key == "--csv") cfg.csv = value;
        else if (key == "--yolo-model") cfg.model = value;
        else if (key == "--homography-file") cfg.homography = value;
        else if (key == "--yolo-conf-threshold") cfg.conf = std::stof(value);
        else if (key == "--max-frames") cfg.maxFrames = std::stoi(value);
        else if (key == "--no-ui") cfg.noUi = value == "1" || value == "true";
        else if (key == "--detector" || key == "--tracker" || key == "--export-csv") {
            continue;
        }
    }
    return cfg;
}

bool looksLikeRefereeColor(const cv::Mat& frame, const cv::Rect& bbox) {
    cv::Rect box = bbox & cv::Rect(0, 0, frame.cols, frame.rows);
    if (box.width < 6 || box.height < 16) return false;

    const int marginX = std::max(1, box.width / 8);
    cv::Rect torso(box.x + marginX,
                   box.y,
                   std::max(1, box.width - 2 * marginX),
                   std::max(4, static_cast<int>(box.height * 0.62)));
    torso &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (torso.area() <= 0) return false;

    cv::Mat hsv;
    cv::cvtColor(frame(torso), hsv, cv::COLOR_BGR2HSV);

    cv::Mat warmMaskA;
    cv::Mat warmMaskB;
    cv::inRange(hsv, cv::Scalar(0, 65, 70), cv::Scalar(35, 255, 255), warmMaskA);
    cv::inRange(hsv, cv::Scalar(170, 65, 70), cv::Scalar(179, 255, 255), warmMaskB);
    const double warmRatio = static_cast<double>(cv::countNonZero(warmMaskA) + cv::countNonZero(warmMaskB)) /
                             static_cast<double>(torso.area());
    return warmRatio > 0.16;
}

bool hasPitchEnvironment(const cv::Mat& frame, const cv::Rect& bbox) {
    cv::Rect box = bbox & cv::Rect(0, 0, frame.cols, frame.rows);
    if (box.width < 6 || box.height < 20) return false;

    const float aspect = static_cast<float>(box.height) / static_cast<float>(std::max(1, box.width));
    if (aspect < 1.1f || aspect > 7.0f) return false;

    cv::Rect context(
        std::max(0, static_cast<int>(box.x - 0.6f * box.width)),
        std::max(0, static_cast<int>(box.y - 0.15f * box.height)),
        static_cast<int>(2.2f * box.width),
        static_cast<int>(1.3f * box.height));
    context &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (context.area() <= 0) return false;

    cv::Mat hsv;
    cv::cvtColor(frame(context), hsv, cv::COLOR_BGR2HSV);
    cv::Mat grassMask;
    cv::inRange(hsv, cv::Scalar(32, 25, 35), cv::Scalar(95, 255, 255), grassMask);
    const double grassRatio = static_cast<double>(cv::countNonZero(grassMask)) /
                              static_cast<double>(context.area());
    return grassRatio > 0.55;
}

bool footTouchesPitch(const cv::Mat& frame, const cv::Rect& bbox) {
    cv::Rect box = bbox & cv::Rect(0, 0, frame.cols, frame.rows);
    if (box.width < 6 || box.height < 20) return false;

    const int cx = box.x + box.width / 2;
    const int patchHalfW = std::max(3, box.width / 5);
    const int patchH = std::max(4, box.height / 7);
    cv::Rect patch(cx - patchHalfW,
                   box.y + box.height - patchH,
                   2 * patchHalfW,
                   patchH);
    patch &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (patch.area() <= 0) return false;

    cv::Mat hsv;
    cv::cvtColor(frame(patch), hsv, cv::COLOR_BGR2HSV);
    cv::Mat grassMask;
    cv::inRange(hsv, cv::Scalar(32, 25, 35), cv::Scalar(95, 255, 255), grassMask);
    const double grassRatio = static_cast<double>(cv::countNonZero(grassMask)) /
                              static_cast<double>(patch.area());
    return grassRatio > 0.40;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg = parseArgs(argc, argv);
    std::filesystem::create_directories(std::filesystem::path(cfg.output).parent_path());
    std::filesystem::create_directories(std::filesystem::path(cfg.csv).parent_path());

    YoloOnnxDetector detector;
    if (!detector.load(cfg.model)) return 1;

    cv::VideoCapture cap(cfg.input);
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] No se pudo abrir: " << cfg.input << std::endl;
        return 1;
    }

    const double fps = cap.get(cv::CAP_PROP_FPS) > 0 ? cap.get(cv::CAP_PROP_FPS) : 25.0;
    const cv::Size outSize(1280, 720);
    cv::VideoWriter writer(cfg.output, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, outSize);
    if (!writer.isOpened()) {
        std::cerr << "[ERROR] No se pudo crear: " << cfg.output << std::endl;
        return 1;
    }

    ViewTransformer viewTransformer;
    viewTransformer.load(cfg.homography);
    SimpleTracker tracker;
    SimpleTracker refereeTracker;
    TeamColorAssigner teamAssigner;
    BallLocator ballLocator;
    CameraMovementEstimator cameraMovementEstimator;
    PlayerBallAssigner playerBallAssigner;
    RefereeValidator refereeValidator;
    SpeedAndDistanceEstimator speedAndDistanceEstimator;
    TeamTacticalAnalyzer tacticalAnalyzer;
    HeatmapAccumulator heatmapAccumulator(12, 18);
    MatchVideoRenderer renderer;
    MetricsExporter exporter;
    exporter.open(cfg.csv);

    int frameIndex = 0;
    int possessionA = 0;
    int possessionB = 0;
    int lastOwnerId = -1;
    int lastOwnerTeam = -1;
    int possessionHoldFrames = 0;
    int pendingOwnerId = -1;
    int pendingOwnerTeam = -1;
    int pendingOwnerCount = 0;

    cv::Mat frame;
    cv::Mat previousFrame;
    while (cap.read(frame)) {
        frameIndex++;
        if (cfg.maxFrames > 0 && frameIndex > cfg.maxFrames) break;
        cv::resize(frame, frame, outSize);
        // The global camera delta is estimated before any per-object reasoning so player motion
        // is not inflated by pan/tilt from the broadcast camera.
        const cv::Point2f cameraMotion = previousFrame.empty()
            ? cv::Point2f(0.0f, 0.0f)
            : cameraMovementEstimator.estimateDelta(previousFrame, frame);

        // We pull all classes from the detector with a low floor and then apply
        // class-specific validation here. This keeps weak ball proposals available
        // without flooding the player pipeline with low-score people.
        std::vector<Detection> detections = detector.detect(frame, std::min(cfg.conf, 0.02f));
        std::vector<Detection> playersDetections;
        std::vector<Detection> refereeDetections;
        std::vector<Detection> ballDetections;
        for (const auto& det : detections) {
            if (det.cls == ObjectClass::Ball) ballDetections.push_back(det);
            else if (det.cls == ObjectClass::Referee &&
                     !looksLikeRefereeColor(frame, det.bbox) &&
                     det.score >= std::max(0.28f, cfg.conf + 0.12f) &&
                     hasPitchEnvironment(frame, det.bbox) &&
                     footTouchesPitch(frame, det.bbox)) {
                refereeDetections.push_back(det);
            } else if (det.cls == ObjectClass::Referee &&
                     hasPitchEnvironment(frame, det.bbox) &&
                     footTouchesPitch(frame, det.bbox)) {
                if (det.score >= std::max(0.20f, cfg.conf + 0.08f)) {
                    refereeDetections.push_back(det);
                }
            } else if (det.cls == ObjectClass::Player &&
                     det.score >= cfg.conf &&
                     hasPitchEnvironment(frame, det.bbox) &&
                     footTouchesPitch(frame, det.bbox)) {
                playersDetections.push_back(det);
            }
        }

        auto applyDetectionNms = [](std::vector<Detection>& detections, float threshold) {
            if (detections.empty()) return;
            std::vector<cv::Rect> boxes;
            std::vector<float> scores;
            boxes.reserve(detections.size());
            scores.reserve(detections.size());
            for (const auto& detection : detections) {
                boxes.push_back(detection.bbox);
                scores.push_back(detection.score);
            }
            const std::vector<int> keep = applyNms(boxes, scores, threshold);
            std::vector<Detection> filtered;
            filtered.reserve(keep.size());
            for (int idx : keep) {
                filtered.push_back(detections[idx]);
            }
            detections.swap(filtered);
        };
        applyDetectionNms(playersDetections, 0.45f);
        applyDetectionNms(refereeDetections, 0.45f);
        applyDetectionNms(ballDetections, 0.30f);

        // Tracking runs after detection cleanup so team assignment, homography and
        // tactical metrics operate on stable track ids instead of raw boxes.
        std::vector<Track> players = tracker.update(playersDetections, fps);
        std::vector<Track> refereeCandidates = refereeTracker.update(refereeDetections, fps);
        for (auto& player : players) {
            player.team = teamAssigner.classify(frame, player.bbox, player.id);
            player.imageFoot.x -= cameraMotion.x;
            player.imageFoot.y -= cameraMotion.y;
            auto fieldPoint = viewTransformer.transformPoint(player.imageFoot);
            if (fieldPoint.has_value()) {
                player.fieldPos = fieldPoint.value();
                player.hasField = true;
            }
        }
        speedAndDistanceEstimator.update(players, fps);

        for (auto& referee : refereeCandidates) {
            referee.team = -1;
            referee.imageFoot.x -= cameraMotion.x;
            referee.imageFoot.y -= cameraMotion.y;
            auto fieldPoint = viewTransformer.transformPoint(referee.imageFoot);
            if (fieldPoint.has_value()) {
                referee.fieldPos = fieldPoint.value();
                referee.hasField = true;
            }
        }

        std::vector<Track> reliablePlayers;
        reliablePlayers.reserve(players.size());
        for (const auto& player : players) {
            if (player.hasField && player.team >= 0) {
                reliablePlayers.push_back(player);
            }
        }

        const RefereeValidationSummary refereeSummary =
            refereeValidator.validate(frame, refereeCandidates, reliablePlayers, teamAssigner, 1);
        const std::vector<Track>& referees = refereeSummary.confirmed;

        // Ball validation is intentionally stricter than player validation. Tactical
        // logic uses only stable ball states; doubtful candidates are allowed to exist
        // for debugging but should not drive possession or minimap decisions.
        BallState ball = ballLocator.update(frame, ballDetections, reliablePlayers, viewTransformer.homography());

        FrameMetrics metrics;
        metrics.frame = frameIndex;
        metrics.timestampSec = frameIndex / fps;
        metrics.ball = ball;
        metrics.cameraMotion = cameraMotion;
        metrics.refereeCount = static_cast<int>(referees.size());
        metrics.refereeFalseCandidatesCount = refereeSummary.falseCandidatesCount;
        metrics.refereeConfidence = refereeSummary.refereeConfidence;
        for (const auto& p : reliablePlayers) {
            if (p.team == 0) metrics.teamACount++;
            if (p.team == 1) metrics.teamBCount++;
        }

        const bool reliableBall = ball.visible && ball.hasField && ball.stable &&
                                  (ball.confidenceLabel == "HIGH" || ball.confidenceLabel == "MEDIUM");
        int ownerFromImage = reliableBall ? playerBallAssigner.assignBallToPlayer(reliablePlayers, ball.bbox) : -1;
        float ownerDistancePx = std::numeric_limits<float>::max();
        int ownerTeamCandidate = -1;
        if (ownerFromImage != -1) {
            for (const auto& p : reliablePlayers) {
                if (p.id != ownerFromImage || p.team < 0) continue;
                const float imageDistance = static_cast<float>(
                    BBoxUtils::measureDistance(BBoxUtils::getCenterOfBBox(ball.bbox), p.imageFoot));
                ownerDistancePx = imageDistance;
                ownerTeamCandidate = p.team;
                break;
            }
        }

        if (ownerFromImage == -1 && reliableBall && lastOwnerId != -1 && possessionHoldFrames > 0) {
            for (const auto& p : reliablePlayers) {
                if (p.id != lastOwnerId || p.team < 0) continue;
                const float imageDistance = static_cast<float>(
                    BBoxUtils::measureDistance(BBoxUtils::getCenterOfBBox(ball.bbox), p.imageFoot));
                if (imageDistance <= 48.0f) {
                    ownerFromImage = p.id;
                    ownerTeamCandidate = p.team;
                    ownerDistancePx = imageDistance;
                }
                break;
            }
        }

        int acceptedOwnerId = -1;
        int acceptedOwnerTeam = -1;
        float acceptedOwnerDistancePx = ownerDistancePx;
        if (ownerFromImage != -1 && ownerTeamCandidate >= 0) {
            if (lastOwnerId == -1 || ownerFromImage == lastOwnerId) {
                acceptedOwnerId = ownerFromImage;
                acceptedOwnerTeam = ownerTeamCandidate;
                pendingOwnerId = -1;
                pendingOwnerTeam = -1;
                pendingOwnerCount = 0;
            } else {
                if (ownerFromImage == pendingOwnerId) {
                    pendingOwnerCount++;
                } else {
                    pendingOwnerId = ownerFromImage;
                    pendingOwnerTeam = ownerTeamCandidate;
                    pendingOwnerCount = 1;
                }

                if (pendingOwnerCount >= 2 || ownerDistancePx <= 24.0f) {
                    acceptedOwnerId = ownerFromImage;
                    acceptedOwnerTeam = ownerTeamCandidate;
                    pendingOwnerId = -1;
                    pendingOwnerTeam = -1;
                    pendingOwnerCount = 0;
                } else if (possessionHoldFrames > 0) {
                    acceptedOwnerId = lastOwnerId;
                    acceptedOwnerTeam = lastOwnerTeam;
                }
            }
        }

        for (const auto& p : reliablePlayers) {
            if (p.id == acceptedOwnerId && p.team >= 0) {
                metrics.possession.ownerId = p.id;
                metrics.possession.team = acceptedOwnerTeam;
                metrics.possession.distanceM = static_cast<float>(
                    BBoxUtils::measureDistance(BBoxUtils::getCenterOfBBox(ball.bbox), p.imageFoot));
                lastOwnerId = p.id;
                lastOwnerTeam = acceptedOwnerTeam;
                possessionHoldFrames = 3;
                break;
            }
        }

        if (metrics.possession.ownerId == -1) {
            if (possessionHoldFrames > 0) {
                possessionHoldFrames--;
            } else {
                lastOwnerId = -1;
                lastOwnerTeam = -1;
            }
        }
        if (metrics.possession.team == 0) possessionA++;
        if (metrics.possession.team == 1) possessionB++;
        const int possessionTotal = possessionA + possessionB;
        metrics.possession.framesTeamA = possessionA;
        metrics.possession.framesTeamB = possessionB;
        metrics.possession.pctA = possessionTotal > 0 ? 100.0f * possessionA / possessionTotal : 0.0f;
        metrics.possession.pctB = possessionTotal > 0 ? 100.0f * possessionB / possessionTotal : 0.0f;

        // Collective metrics are computed from field coordinates only after team labels,
        // homography and spatial filters have already accepted each point.
        const TeamTacticalFrame tactical = tacticalAnalyzer.analyze(reliablePlayers, ball);
        metrics.validFieldPoints = tactical.validPointsCount;
        metrics.teamADefThird = tactical.teamADefThird;
        metrics.teamAMidThird = tactical.teamAMidThird;
        metrics.teamAAttThird = tactical.teamAAttThird;
        metrics.teamBDefThird = tactical.teamBDefThird;
        metrics.teamBMidThird = tactical.teamBMidThird;
        metrics.teamBAttThird = tactical.teamBAttThird;
        metrics.teamALeftLane = tactical.teamALeftLane;
        metrics.teamACenterLane = tactical.teamACenterLane;
        metrics.teamARightLane = tactical.teamARightLane;
        metrics.teamBLeftLane = tactical.teamBLeftLane;
        metrics.teamBCenterLane = tactical.teamBCenterLane;
        metrics.teamBRightLane = tactical.teamBRightLane;
        metrics.teamABlockHeight = tactical.teamABlockHeight;
        metrics.teamBBlockHeight = tactical.teamBBlockHeight;
        metrics.teamAWidthM = tactical.teamAWidthM;
        metrics.teamALengthM = tactical.teamALengthM;
        metrics.teamBWidthM = tactical.teamBWidthM;
        metrics.teamBLengthM = tactical.teamBLengthM;

        heatmapAccumulator.update(reliablePlayers);
        const HeatmapSnapshot heatSnapshot = heatmapAccumulator.snapshotNormalized();
        const cv::Point teamAPeak = heatmapAccumulator.teamAPeakCell();
        const cv::Point teamBPeak = heatmapAccumulator.teamBPeakCell();
        metrics.teamAHeatPeakRow = teamAPeak.y;
        metrics.teamAHeatPeakCol = teamAPeak.x;
        metrics.teamBHeatPeakRow = teamBPeak.y;
        metrics.teamBHeatPeakCol = teamBPeak.x;
        metrics.teamAHeatDensity = heatmapAccumulator.teamADensity();
        metrics.teamBHeatDensity = heatmapAccumulator.teamBDensity();

        metrics.attackingTeamProbable = tactical.attackingTeamProbable;
        metrics.defendingTeamProbable = tactical.defendingTeamProbable;

        // Rendering is the last step. By this point the frame already contains the
        // filtered tactical state that also goes to CSV, so UI and export stay aligned.
        renderer.render(frame, reliablePlayers, referees, ball, metrics,
                        {teamAssigner.colorForTeam(0), teamAssigner.colorForTeam(1)}, heatSnapshot);
        exporter.write(metrics, reliablePlayers);
        writer.write(frame);

        if (!cfg.noUi) {
            cv::imshow("Football Player Analysis C++", frame);
            int key = cv::waitKey(1);
            if (key == 27 || key == 'q') break;
        }
        previousFrame = frame.clone();
    }

    exporter.close();
    writer.release();
    cap.release();
    return 0;
}
