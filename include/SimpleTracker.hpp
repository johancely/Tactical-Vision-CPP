#pragma once

#include "FootballTypes.hpp"

#include <unordered_map>

class SimpleTracker {
public:
    std::vector<Track> update(const std::vector<Detection>& detections, double fps);

private:
    struct State {
        Track track;
        cv::Point2f lastFieldPos = cv::Point2f(-1.0f, -1.0f);
        int missed = 0;
    };

    int nextId_ = 0;
    std::unordered_map<int, State> tracks_;
};
