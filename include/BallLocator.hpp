#pragma once

#include "FootballTypes.hpp"

#include <optional>

class BallLocator {
public:
    BallState update(const cv::Mat& frame,
                     const std::vector<Detection>& yoloBalls,
                     const std::vector<Track>& players,
                     const cv::Mat& homography);

private:
    struct Candidate {
        cv::Rect bbox;
        cv::Point2f imagePos = cv::Point2f(-1.0f, -1.0f);
        cv::Point2f fieldPos = cv::Point2f(-1.0f, -1.0f);
        float score = 0.0f;
        float linePenalty = 0.0f;
        bool fromYolo = false;
    };

    std::vector<Candidate> detectClassic(const cv::Mat& frame,
                                         const std::vector<Track>& players,
                                         const cv::Mat& homography,
                                         const cv::Mat& fieldMask,
                                         const cv::Mat& lineMask,
                                         const std::optional<cv::Point2f>& yoloAnchor,
                                         int& rejectedCount) const;
    bool plausibleCandidate(const cv::Mat& frame, const cv::Rect& bbox) const;
    cv::Point2f project(const cv::Point2f& point, const cv::Mat& homography) const;
    float scoreCandidate(const cv::Mat& frame,
                         const cv::Rect& bbox,
                         const std::vector<Track>& players,
                         const cv::Mat& homography,
                         const cv::Mat& fieldMask,
                         const cv::Mat& lineMask,
                         const std::optional<cv::Point2f>& yoloAnchor,
                         bool fromYolo,
                         Candidate& outCandidate) const;
    std::string labelForScore(float score) const;

    BallState last_;
    int stableHits_ = 0;
    int missedFrames_ = 0;
};
