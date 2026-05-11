#pragma once

#include "FootballTypes.hpp"

#include <unordered_map>

class SpeedAndDistanceEstimator {
public:
    void update(std::vector<Track>& players, double fps);

private:
    std::unordered_map<int, cv::Point2f> lastFieldById_;
    std::unordered_map<int, float> distanceById_;
    double maxPlausibleSpeedMps_ = 12.0;
};
