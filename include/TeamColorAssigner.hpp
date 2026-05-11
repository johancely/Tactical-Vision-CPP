#pragma once

#include "FootballTypes.hpp"

#include <deque>
#include <unordered_map>

class TeamColorAssigner {
public:
    int classify(const cv::Mat& frame, const cv::Rect& bbox, int trackId);
    cv::Scalar colorForTeam(int team) const;
    bool sampleTorsoColor(const cv::Mat& frame, const cv::Rect& bbox, cv::Vec3f& bgrColor) const;
    bool isTrained() const { return trained_; }

private:
    bool extractPlayerColor(const cv::Mat& frame, const cv::Rect& bbox, cv::Vec3f& bgrColor) const;
    void trainIfReady();
    int vote(int trackId, int team);

    bool trained_ = false;
    std::vector<cv::Vec3f> samples_;
    cv::Vec3f centers_[2] = {cv::Vec3f(0, 0, 255), cv::Vec3f(255, 255, 255)};
    int clusterToTeam_[2] = {0, 1};
    std::unordered_map<int, std::deque<int>> votes_;
};
