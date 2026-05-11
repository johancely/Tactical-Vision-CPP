#pragma once

#include "FootballTypes.hpp"
#include "HeatmapAccumulator.hpp"

class MatchVideoRenderer {
public:
    void render(cv::Mat& frame,
                const std::vector<Track>& players,
                const std::vector<Track>& referees,
                const BallState& ball,
                const FrameMetrics& metrics,
                const std::vector<cv::Scalar>& teamColors,
                const HeatmapSnapshot& heatmap) const;

private:
    void drawPlayer(cv::Mat& frame, const Track& player, const cv::Scalar& color, bool hasBall) const;
    void drawBall(cv::Mat& frame, const BallState& ball) const;
    void drawPanel(cv::Mat& frame, const FrameMetrics& metrics) const;
    void drawMiniMap(cv::Mat& frame,
                     const std::vector<Track>& players,
                     const std::vector<Track>& referees,
                     const BallState& ball,
                     const std::vector<cv::Scalar>& teamColors,
                     const HeatmapSnapshot& heatmap) const;
};
