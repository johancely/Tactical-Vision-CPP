#pragma once

#include "FootballTypes.hpp"

#include <opencv2/opencv.hpp>

#include <vector>

struct HeatmapSnapshot {
    cv::Mat teamA;
    cv::Mat teamB;
    int rows = 0;
    int cols = 0;
};

class HeatmapAccumulator {
public:
    HeatmapAccumulator(int rows = 12, int cols = 18);

    void update(const std::vector<Track>& players);
    HeatmapSnapshot snapshotNormalized() const;
    void reset();

    cv::Point teamAPeakCell() const;
    cv::Point teamBPeakCell() const;
    double teamADensity() const;
    double teamBDensity() const;

private:
    cv::Point cellFromField(const cv::Point2f& fieldPos) const;
    cv::Point peakCell(const cv::Mat& grid) const;
    double density(const cv::Mat& grid) const;

    int rows_;
    int cols_;
    cv::Mat teamA_;
    cv::Mat teamB_;
};
