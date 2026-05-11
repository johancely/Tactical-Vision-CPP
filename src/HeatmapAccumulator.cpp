#include "HeatmapAccumulator.hpp"

#include <algorithm>

namespace {
constexpr float kFieldLengthM = 105.0f;
constexpr float kFieldWidthM = 68.0f;
}

HeatmapAccumulator::HeatmapAccumulator(int rows, int cols)
    : rows_(std::max(1, rows)),
      cols_(std::max(1, cols)),
      teamA_(cv::Mat::zeros(rows_, cols_, CV_32F)),
      teamB_(cv::Mat::zeros(rows_, cols_, CV_32F)) {}

cv::Point HeatmapAccumulator::cellFromField(const cv::Point2f& fieldPos) const {
    const float clampedX = std::clamp(fieldPos.x, 0.0f, kFieldLengthM);
    const float clampedY = std::clamp(fieldPos.y, 0.0f, kFieldWidthM);

    int col = static_cast<int>((clampedX / kFieldLengthM) * static_cast<float>(cols_));
    int row = static_cast<int>((clampedY / kFieldWidthM) * static_cast<float>(rows_));

    col = std::clamp(col, 0, cols_ - 1);
    row = std::clamp(row, 0, rows_ - 1);
    return cv::Point(col, row);
}

void HeatmapAccumulator::update(const std::vector<Track>& players) {
    for (const auto& player : players) {
        if (!player.hasField || player.team < 0) {
            continue;
        }

        const cv::Point cell = cellFromField(player.fieldPos);
        if (player.team == 0) {
            teamA_.at<float>(cell.y, cell.x) += 1.0f;
        } else if (player.team == 1) {
            teamB_.at<float>(cell.y, cell.x) += 1.0f;
        }
    }
}

HeatmapSnapshot HeatmapAccumulator::snapshotNormalized() const {
    HeatmapSnapshot result;
    result.rows = rows_;
    result.cols = cols_;
    result.teamA = teamA_.clone();
    result.teamB = teamB_.clone();

    double maxA = 0.0;
    double maxB = 0.0;
    cv::minMaxLoc(teamA_, nullptr, &maxA);
    cv::minMaxLoc(teamB_, nullptr, &maxB);
    const double globalMax = std::max(maxA, maxB);

    if (globalMax > 0.0) {
        result.teamA /= static_cast<float>(globalMax);
        result.teamB /= static_cast<float>(globalMax);
    }

    return result;
}

void HeatmapAccumulator::reset() {
    teamA_.setTo(0.0f);
    teamB_.setTo(0.0f);
}

cv::Point HeatmapAccumulator::peakCell(const cv::Mat& grid) const {
    double maxValue = 0.0;
    cv::Point maxLoc(0, 0);
    cv::minMaxLoc(grid, nullptr, &maxValue, nullptr, &maxLoc);
    return maxLoc;
}

cv::Point HeatmapAccumulator::teamAPeakCell() const {
    return peakCell(teamA_);
}

cv::Point HeatmapAccumulator::teamBPeakCell() const {
    return peakCell(teamB_);
}

double HeatmapAccumulator::density(const cv::Mat& grid) const {
    const double total = static_cast<double>(cv::sum(grid)[0]);
    const int cellCount = rows_ * cols_;
    if (cellCount <= 0) {
        return 0.0;
    }

    const double avg = total / static_cast<double>(cellCount);

    double maxA = 0.0;
    double maxB = 0.0;
    cv::minMaxLoc(teamA_, nullptr, &maxA);
    cv::minMaxLoc(teamB_, nullptr, &maxB);
    const double globalMax = std::max(maxA, maxB);
    if (globalMax <= 0.0) {
        return 0.0;
    }

    return avg / globalMax;
}

double HeatmapAccumulator::teamADensity() const {
    return density(teamA_);
}

double HeatmapAccumulator::teamBDensity() const {
    return density(teamB_);
}
