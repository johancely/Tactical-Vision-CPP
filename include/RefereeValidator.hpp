#pragma once

#include "FootballTypes.hpp"

#include <deque>
#include <opencv2/opencv.hpp>
#include <unordered_map>
#include <vector>

class TeamColorAssigner;

struct RefereeValidationSummary {
    std::vector<Track> confirmed;
    int falseCandidatesCount = 0;
    float refereeConfidence = 0.0f;
};

class RefereeValidator {
public:
    RefereeValidationSummary validate(const cv::Mat& frame,
                                      const std::vector<Track>& candidates,
                                      const std::vector<Track>& players,
                                      const TeamColorAssigner& teamAssigner,
                                      int maxVisible = 1);

    static float geometryScore(const cv::Rect& bbox);
    static float nonOverlapScore(const cv::Rect& bbox, const std::vector<Track>& players);

private:
    float colorDistinctScore(const cv::Mat& frame,
                             const Track& candidate,
                             const TeamColorAssigner& teamAssigner) const;
    float fieldPositionScore(const Track& candidate) const;
    float temporalScore(int trackId, bool currentPass);

    std::unordered_map<int, std::deque<bool>> history_;
};
