#pragma once

#include "FootballTypes.hpp"

class PlayerBallAssigner {
public:
    int assignBallToPlayer(const std::vector<Track>& players, const cv::Rect& ballBBox) const;

private:
    double maxPlayerBallDistancePx_ = 70.0;
};
