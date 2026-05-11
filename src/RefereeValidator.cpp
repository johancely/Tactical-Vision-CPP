#include "RefereeValidator.hpp"

#include "DetectionFilters.hpp"
#include "TeamColorAssigner.hpp"

#include <algorithm>
#include <cmath>

namespace {

float clamp01(float value) {
    return std::clamp(value, 0.0f, 1.0f);
}

float colorDistance(const cv::Vec3f& a, const cv::Vec3f& b) {
    const cv::Vec3f d = a - b;
    return std::sqrt(d.dot(d));
}

}  // namespace

float RefereeValidator::geometryScore(const cv::Rect& bbox) {
    if (bbox.width <= 0 || bbox.height <= 0) return 0.0f;
    const float aspect = static_cast<float>(bbox.height) / static_cast<float>(bbox.width);
    const float area = static_cast<float>(bbox.area());
    const float aspectScore = 1.0f - clamp01(std::abs(aspect - 2.8f) / 2.0f);
    const float areaScore = 1.0f - clamp01(std::abs(area - 1500.0f) / 1800.0f);
    return 0.55f * aspectScore + 0.45f * areaScore;
}

float RefereeValidator::nonOverlapScore(const cv::Rect& bbox, const std::vector<Track>& players) {
    float maxIou = 0.0f;
    for (const auto& player : players) {
        maxIou = std::max(maxIou, computeIoU(bbox, player.bbox));
    }
    if (maxIou >= 0.35f) return 0.0f;
    return 1.0f - clamp01(maxIou / 0.35f);
}

float RefereeValidator::fieldPositionScore(const Track& candidate) const {
    if (!candidate.hasField) return 0.0f;
    if (candidate.fieldPos.x < 0.0f || candidate.fieldPos.x > 105.0f) return 0.0f;
    if (candidate.fieldPos.y < 0.0f || candidate.fieldPos.y > 68.0f) return 0.0f;
    return 1.0f;
}

float RefereeValidator::temporalScore(int trackId, bool currentPass) {
    auto& history = history_[trackId];
    history.push_back(currentPass);
    if (history.size() > 5) history.pop_front();

    int positive = 0;
    for (bool value : history) {
        if (value) positive++;
    }
    return static_cast<float>(positive) / static_cast<float>(history.size());
}

float RefereeValidator::colorDistinctScore(const cv::Mat& frame,
                                           const Track& candidate,
                                           const TeamColorAssigner& teamAssigner) const {
    cv::Vec3f color;
    if (!teamAssigner.sampleTorsoColor(frame, candidate.bbox, color)) {
        return 0.0f;
    }

    cv::Mat sample(1, 1, CV_32FC3, cv::Scalar(color[0], color[1], color[2]));
    cv::Mat bgr8;
    sample.convertTo(bgr8, CV_8UC3);
    cv::Mat hsv;
    cv::cvtColor(bgr8, hsv, cv::COLOR_BGR2HSV);
    const cv::Vec3b hsvValue = hsv.at<cv::Vec3b>(0, 0);

    float distinctScore = 0.35f;
    if (teamAssigner.isTrained()) {
        const cv::Scalar a = teamAssigner.colorForTeam(0);
        const cv::Scalar b = teamAssigner.colorForTeam(1);
        const float minDistance = std::min(
            colorDistance(color, cv::Vec3f(a[0], a[1], a[2])),
            colorDistance(color, cv::Vec3f(b[0], b[1], b[2])));
        distinctScore = clamp01(minDistance / 140.0f);
    }

    const bool refereePalette =
        ((hsvValue[0] <= 35 || hsvValue[0] >= 170) && hsvValue[1] >= 70) ||
        (hsvValue[0] >= 18 && hsvValue[0] <= 40 && hsvValue[1] >= 80) ||
        (hsvValue[0] >= 80 && hsvValue[0] <= 105 && hsvValue[1] >= 40) ||
        (hsvValue[2] < 65);
    if (refereePalette) {
        distinctScore = std::max(distinctScore, 0.75f);
    }

    return distinctScore;
}

RefereeValidationSummary RefereeValidator::validate(const cv::Mat& frame,
                                                    const std::vector<Track>& candidates,
                                                    const std::vector<Track>& players,
                                                    const TeamColorAssigner& teamAssigner,
                                                    int maxVisible) {
    struct ScoredReferee {
        Track track;
        float score = 0.0f;
        bool confirmed = false;
    };

    std::vector<ScoredReferee> scored;
    scored.reserve(candidates.size());
    int falseCandidates = 0;

    for (const auto& candidate : candidates) {
        const float geometry = geometryScore(candidate.bbox);
        const float color = colorDistinctScore(frame, candidate, teamAssigner);
        const float field = fieldPositionScore(candidate);
        const float overlap = nonOverlapScore(candidate.bbox, players);
        const bool basePass = geometry >= 0.45f && field > 0.0f && overlap > 0.0f;
        const float temporal = temporalScore(candidate.id, basePass);
        const float finalScore =
            0.25f * geometry +
            0.25f * color +
            0.20f * field +
            0.20f * temporal +
            0.10f * overlap;

        const bool confirmed = finalScore >= 0.65f && temporal >= 0.60f;
        if (!confirmed) {
            falseCandidates++;
        }

        scored.push_back(ScoredReferee{candidate, finalScore, confirmed});
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredReferee& a, const ScoredReferee& b) {
        return a.score > b.score;
    });

    RefereeValidationSummary summary;
    summary.falseCandidatesCount = falseCandidates;
    float confidenceSum = 0.0f;
    for (const auto& item : scored) {
        if (!item.confirmed) continue;
        summary.confirmed.push_back(item.track);
        confidenceSum += item.score;
        if (static_cast<int>(summary.confirmed.size()) >= maxVisible) break;
    }
    if (!summary.confirmed.empty()) {
        summary.refereeConfidence = confidenceSum / static_cast<float>(summary.confirmed.size());
    }
    return summary;
}
