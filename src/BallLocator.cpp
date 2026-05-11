#include "BallLocator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace {

cv::Point2f center(const cv::Rect& box) {
    return cv::Point2f(box.x + box.width / 2.0f, box.y + box.height / 2.0f);
}

bool finitePoint(const cv::Point2f& p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

float clamp01(float value) {
    return std::clamp(value, 0.0f, 1.0f);
}

bool insidePlayerTorso(const cv::Point2f& point, const Track& player) {
    if (!player.bbox.contains(cv::Point(static_cast<int>(std::round(point.x)),
                                        static_cast<int>(std::round(point.y))))) {
        return false;
    }

    const float footBandTop = static_cast<float>(player.bbox.y) + static_cast<float>(player.bbox.height) * 0.72f;
    return point.y < footBandTop;
}

bool insideAnyPlayerTorso(const cv::Point2f& point, const std::vector<Track>& players) {
    for (const auto& player : players) {
        if (insidePlayerTorso(point, player)) {
            return true;
        }
    }
    return false;
}

bool insideAnyPlayerBox(const cv::Point2f& point, const std::vector<Track>& players) {
    for (const auto& player : players) {
        if (player.bbox.contains(cv::Point(static_cast<int>(std::round(point.x)),
                                           static_cast<int>(std::round(point.y))))) {
            return true;
        }
    }
    return false;
}

float maxPlayerOverlapRatio(const cv::Rect& box, const std::vector<Track>& players) {
    if (box.area() <= 0) return 0.0f;
    float best = 0.0f;
    for (const auto& player : players) {
        const cv::Rect overlap = box & player.bbox;
        if (overlap.area() <= 0) continue;
        best = std::max(best, static_cast<float>(overlap.area()) /
                                  static_cast<float>(box.area()));
    }
    return best;
}

float grassRingRatio(const cv::Mat& fieldMask, const cv::Rect& box) {
    if (box.area() <= 0 || fieldMask.empty()) return 0.0f;

    const int padX = std::max(4, box.width / 2);
    const int padY = std::max(4, box.height / 2);
    cv::Rect outer(box.x - padX, box.y - padY, box.width + 2 * padX, box.height + 2 * padY);
    outer &= cv::Rect(0, 0, fieldMask.cols, fieldMask.rows);
    if (outer.area() <= 0) return 0.0f;

    cv::Mat ringMask = cv::Mat::zeros(outer.size(), CV_8UC1);
    ringMask.setTo(255);
    const cv::Rect inner(box.x - outer.x, box.y - outer.y, box.width, box.height);
    cv::rectangle(ringMask, inner, cv::Scalar(0), cv::FILLED);

    cv::Mat ringPixels;
    cv::bitwise_and(fieldMask(outer), ringMask, ringPixels);
    const int ringArea = cv::countNonZero(ringMask);
    if (ringArea <= 0) return 0.0f;
    return static_cast<float>(cv::countNonZero(ringPixels)) /
           static_cast<float>(ringArea);
}

float lineNeighborhoodRatio(const cv::Mat& lineMask, const cv::Rect& box) {
    if (box.area() <= 0 || lineMask.empty()) return 0.0f;
    const int pad = std::max(6, std::max(box.width, box.height));
    cv::Rect roi(box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad);
    roi &= cv::Rect(0, 0, lineMask.cols, lineMask.rows);
    if (roi.area() <= 0) return 0.0f;
    return static_cast<float>(cv::countNonZero(lineMask(roi))) /
           static_cast<float>(roi.area());
}

}  // namespace

cv::Point2f BallLocator::project(const cv::Point2f& point, const cv::Mat& homography) const {
    if (homography.empty() || homography.rows != 3 || homography.cols != 3 || !finitePoint(point)) {
        return cv::Point2f(-1.0f, -1.0f);
    }
    std::vector<cv::Point2f> src{point};
    std::vector<cv::Point2f> dst;
    cv::perspectiveTransform(src, dst, homography);
    return dst.empty() ? cv::Point2f(-1.0f, -1.0f) : dst[0];
}

bool BallLocator::plausibleCandidate(const cv::Mat& frame, const cv::Rect& bbox) const {
    if (bbox.width < 4 || bbox.height < 4 || bbox.width > 28 || bbox.height > 28) return false;
    if (bbox.y < frame.rows * 0.18 || bbox.y > frame.rows * 0.94) return false;
    const float ratio = static_cast<float>(bbox.width) / static_cast<float>(std::max(1, bbox.height));
    if (ratio < 0.5f || ratio > 2.0f) return false;
    return true;
}

float BallLocator::scoreCandidate(const cv::Mat& frame,
                                  const cv::Rect& bbox,
                                  const std::vector<Track>& players,
                                  const cv::Mat& homography,
                                  const cv::Mat& fieldMask,
                                  const cv::Mat& lineMask,
                                  const std::optional<cv::Point2f>& yoloAnchor,
                                  bool fromYolo,
                                  Candidate& outCandidate) const {
    if (!plausibleCandidate(frame, bbox)) return 0.0f;

    const cv::Point2f imageCenter = center(bbox);
    const cv::Point2f fieldPoint = project(imageCenter, homography);
    if (!finitePoint(fieldPoint) ||
        fieldPoint.x < 0.0f || fieldPoint.x > 105.0f ||
        fieldPoint.y < 0.0f || fieldPoint.y > 68.0f) {
        return 0.0f;
    }

    cv::Rect safeBox = bbox & cv::Rect(0, 0, frame.cols, frame.rows);
    if (safeBox.area() <= 0) return 0.0f;

    // The candidate is scored from simple cues that are cheap but complementary:
    // color, compactness, line rejection, player context and temporal continuity.
    cv::Mat hsv;
    cv::cvtColor(frame(safeBox), hsv, cv::COLOR_BGR2HSV);
    cv::Mat whiteMask;
    cv::inRange(hsv, cv::Scalar(0, 0, 160), cv::Scalar(180, 80, 255), whiteMask);
    const float whiteScore = static_cast<float>(cv::countNonZero(whiteMask)) /
                             static_cast<float>(std::max(1, safeBox.area()));

    cv::Mat gray;
    cv::cvtColor(frame(safeBox), gray, cv::COLOR_BGR2GRAY);
    cv::Mat thresh;
    cv::threshold(gray, thresh, 180, 255, cv::THRESH_BINARY);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(thresh, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    float bestCircularity = 0.0f;
    for (const auto& contour : contours) {
        const double area = std::max(1.0, cv::contourArea(contour));
        const double perimeter = std::max(1.0, cv::arcLength(contour, true));
        bestCircularity = std::max(bestCircularity,
                                   static_cast<float>(4.0 * CV_PI * area / (perimeter * perimeter)));
    }

    const float area = static_cast<float>(safeBox.area());
    const float sizeScore = 1.0f - clamp01(std::abs(area - 90.0f) / 210.0f);

    cv::Rect lineRoi = safeBox & cv::Rect(0, 0, lineMask.cols, lineMask.rows);
    float linePenalty = 0.0f;
    if (lineRoi.area() > 0) {
        linePenalty = static_cast<float>(cv::countNonZero(lineMask(lineRoi))) /
                      static_cast<float>(lineRoi.area());
    }
    const float nearbyLinePenalty = lineNeighborhoodRatio(lineMask, safeBox);
    const float overlapRatio = maxPlayerOverlapRatio(safeBox, players);
    const float ringGrass = grassRingRatio(fieldMask, safeBox);

    float playerProximityScore = 0.0f;
    bool overlapsPlayerFootZone = false;
    if (!players.empty()) {
        float minDistance = std::numeric_limits<float>::max();
        for (const auto& player : players) {
            minDistance = std::min(minDistance, static_cast<float>(cv::norm(player.imageFoot - imageCenter)));
            if (player.bbox.contains(cv::Point(static_cast<int>(std::round(imageCenter.x)),
                                               static_cast<int>(std::round(imageCenter.y))))) {
                const float footBandTop = static_cast<float>(player.bbox.y) + static_cast<float>(player.bbox.height) * 0.72f;
                if (imageCenter.y >= footBandTop) {
                    overlapsPlayerFootZone = true;
                }
            }
        }
        playerProximityScore = minDistance < 70.0f ? 1.0f - clamp01(minDistance / 70.0f) : 0.0f;
    }

    const bool insidePlayerBox = insideAnyPlayerBox(imageCenter, players);
    if (insideAnyPlayerTorso(imageCenter, players)) {
        return 0.0f;
    }
    if (!overlapsPlayerFootZone && playerProximityScore > 0.92f) {
        playerProximityScore *= 0.55f;
    }

    // We still allow controlled-ball cases near the player's feet, but only if the
    // blob looks detached enough from the body and keeps some grass around it.
    const bool strongFootBallAppearance =
        overlapsPlayerFootZone &&
        whiteScore >= 0.78f &&
        bestCircularity >= 0.72f &&
        area >= 18.0f &&
        area <= 90.0f &&
        ringGrass >= 0.10f;

    if (overlapRatio > 0.58f) return 0.0f;
    if (insidePlayerBox && overlapRatio > 0.22f && !strongFootBallAppearance) return 0.0f;
    if ((insidePlayerBox || overlapRatio > 0.10f) && ringGrass < 0.08f) return 0.0f;
    if (nearbyLinePenalty > 0.22f && !fromYolo) return 0.0f;

    float temporalScore = 0.0f;
    if (last_.visible && finitePoint(last_.imagePos)) {
        const cv::Point2f predicted = last_.imagePos;
        const float jump = static_cast<float>(cv::norm(predicted - imageCenter));
        if (jump > 85.0f) return 0.0f;
        if (!fromYolo && jump > 55.0f) return 0.0f;
        if (insidePlayerBox && !strongFootBallAppearance) return 0.0f;
        if (!fromYolo && insidePlayerBox && jump > 8.0f) return 0.0f;
        temporalScore = 1.0f - clamp01(jump / 85.0f);
    } else {
        if (insidePlayerBox) return 0.0f;
        temporalScore = 0.45f;
    }

    // A weak YOLO ball proposal is used as an anchor, not as a final truth. It
    // narrows the classic search so white socks and line fragments do not win.
    if (yoloAnchor.has_value() && !fromYolo) {
        const float anchorDistance = static_cast<float>(cv::norm(yoloAnchor.value() - imageCenter));
        if (anchorDistance > 110.0f) return 0.0f;
        if (anchorDistance > 70.0f && !strongFootBallAppearance) return 0.0f;
        temporalScore = std::max(temporalScore, 1.0f - clamp01(anchorDistance / 110.0f));
    }

    const float fieldScore = clamp01(ringGrass);
    float finalScore =
        0.20f * whiteScore +
        0.20f * std::min(bestCircularity, 1.0f) +
        0.15f * sizeScore +
        0.15f * fieldScore +
        0.20f * playerProximityScore +
        0.10f * temporalScore -
        0.35f * linePenalty -
        0.25f * nearbyLinePenalty -
        0.30f * overlapRatio;

    if (fromYolo) {
        finalScore += 0.08f;
    }

    finalScore = clamp01(finalScore);

    outCandidate.bbox = safeBox;
    outCandidate.imagePos = imageCenter;
    outCandidate.fieldPos = fieldPoint;
    outCandidate.score = finalScore;
    outCandidate.linePenalty = linePenalty;
    outCandidate.fromYolo = fromYolo;
    return finalScore;
}

std::vector<BallLocator::Candidate> BallLocator::detectClassic(const cv::Mat& frame,
                                                               const std::vector<Track>& players,
                                                               const cv::Mat& homography,
                                                               const cv::Mat& fieldMask,
                                                               const cv::Mat& fieldLineMask,
                                                               const std::optional<cv::Point2f>& yoloAnchor,
                                                               int& rejectedCount) const {
    std::vector<Candidate> candidates;
    rejectedCount = 0;

    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
    cv::Mat whiteMask;
    cv::inRange(hsv, cv::Scalar(0, 0, 160), cv::Scalar(180, 80, 255), whiteMask);

    cv::Mat candidateMask;
    cv::bitwise_and(whiteMask, fieldMask, candidateMask);
    cv::Mat notLines;
    cv::bitwise_not(fieldLineMask, notLines);
    cv::bitwise_and(candidateMask, notLines, candidateMask);
    cv::morphologyEx(candidateMask, candidateMask, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(candidateMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (const auto& contour : contours) {
        const cv::Rect box = cv::boundingRect(contour) & cv::Rect(0, 0, frame.cols, frame.rows);
        Candidate candidate;
        const float score = scoreCandidate(frame, box, players, homography, fieldMask, fieldLineMask, yoloAnchor, false, candidate);
        if (score >= 0.35f) {
            candidates.push_back(candidate);
        } else {
            rejectedCount++;
        }
    }

    return candidates;
}

std::string BallLocator::labelForScore(float score) const {
    if (score >= 0.70f) return "HIGH";
    if (score >= 0.50f) return "MEDIUM";
    return "LOW";
}

BallState BallLocator::update(const cv::Mat& frame,
                              const std::vector<Detection>& yoloBalls,
                              const std::vector<Track>& players,
                              const cv::Mat& homography) {
    BallState current;
    std::vector<Candidate> candidates;
    int rejectedCount = 0;
    std::optional<cv::Point2f> rawYoloAnchor;
    float rawYoloAnchorScore = -1.0f;

    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
    cv::Mat fieldMask;
    cv::inRange(hsv, cv::Scalar(32, 25, 35), cv::Scalar(95, 255, 255), fieldMask);
    cv::Mat whiteMask;
    cv::inRange(hsv, cv::Scalar(0, 0, 160), cv::Scalar(180, 80, 255), whiteMask);
    cv::Mat lineEdges;
    cv::Canny(whiteMask, lineEdges, 60, 140);
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(lineEdges, lines, 1.0, CV_PI / 180.0, 30, 18, 8);
    cv::Mat fieldLineMask = cv::Mat::zeros(frame.rows, frame.cols, CV_8UC1);
    for (const auto& line : lines) {
        cv::line(fieldLineMask, cv::Point(line[0], line[1]), cv::Point(line[2], line[3]), cv::Scalar(255), 3, cv::LINE_AA);
    }

    // The best raw YOLO proposal is kept as a spatial hint even when its confidence
    // is too low to be rendered directly.
    for (const auto& candidateDet : yoloBalls) {
        if (!plausibleCandidate(frame, candidateDet.bbox)) continue;
        const cv::Point2f imageCenter = center(candidateDet.bbox);
        const cv::Point2f fieldPoint = project(imageCenter, homography);
        if (!finitePoint(fieldPoint) ||
            fieldPoint.x < 0.0f || fieldPoint.x > 105.0f ||
            fieldPoint.y < 0.0f || fieldPoint.y > 68.0f) {
            continue;
        }
        if (candidateDet.score > rawYoloAnchorScore) {
            rawYoloAnchorScore = candidateDet.score;
            rawYoloAnchor = imageCenter;
        }
    }

    for (const auto& candidateDet : yoloBalls) {
        Candidate candidate;
        const float score = scoreCandidate(frame, candidateDet.bbox, players, homography, fieldMask, fieldLineMask, std::nullopt, true, candidate);
        if (score >= 0.35f) {
            // Detector confidence helps, but it does not override the handcrafted
            // validation. A weak YOLO score should not paint a fake ball on screen.
            const float yoloSupport = 0.45f + 0.55f * clamp01(candidateDet.score / 0.25f);
            candidate.score = clamp01(candidate.score * yoloSupport);
            candidates.push_back(candidate);
        } else {
            rejectedCount++;
        }
    }

    int classicRejected = 0;
    std::vector<Candidate> classicCandidates = detectClassic(frame, players, homography, fieldMask, fieldLineMask, rawYoloAnchor, classicRejected);
    rejectedCount += classicRejected;
    candidates.insert(candidates.end(), classicCandidates.begin(), classicCandidates.end());

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.score > b.score;
    });

    if (!candidates.empty()) {
        const Candidate& best = candidates.front();
        current.visible = true;
        current.bbox = best.bbox;
        current.imagePos = best.imagePos;
        current.fieldPos = best.fieldPos;
        current.hasField = finitePoint(best.fieldPos);
        current.confidence = best.score;
        current.confidenceLabel = labelForScore(best.score);
        current.falseCandidatesCount = rejectedCount;
        current.stable = best.score >= 0.58f;
        if (current.stable) {
            stableHits_ = std::min(5, stableHits_ + 1);
            missedFrames_ = 0;
        } else {
            stableHits_ = std::max(0, stableHits_ - 1);
        }
    }

    if (current.visible && current.confidence >= 0.50f) {
        last_ = current;
        return current;
    }

    // A short carry keeps continuity when the ball is occluded for a couple of
    // frames, but the carried state is marked unstable so the rest of the pipeline
    // can decide not to trust it.
    if (last_.visible && missedFrames_ < 5) {
        if (insideAnyPlayerTorso(last_.imagePos, players)) {
            last_ = BallState();
            missedFrames_ = 0;
            current.falseCandidatesCount = rejectedCount;
            current.confidenceLabel = "LOW";
            return current;
        }
        BallState carried = last_;
        carried.visible = true;
        carried.stable = false;
        carried.confidence = std::max(0.0f, carried.confidence * 0.85f);
        carried.confidenceLabel = labelForScore(carried.confidence);
        carried.falseCandidatesCount = rejectedCount;
        missedFrames_++;
        return carried;
    }

    last_ = BallState();
    missedFrames_ = 0;
    current.falseCandidatesCount = rejectedCount;
    current.confidenceLabel = "LOW";
    return current;
}
