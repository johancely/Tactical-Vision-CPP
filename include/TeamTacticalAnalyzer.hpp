#pragma once

#include "FootballTypes.hpp"

#include <string>
#include <vector>

struct TeamTacticalFrame {
    int validPointsCount = 0;
    int teamADefThird = 0;
    int teamAMidThird = 0;
    int teamAAttThird = 0;
    int teamBDefThird = 0;
    int teamBMidThird = 0;
    int teamBAttThird = 0;
    int teamALeftLane = 0;
    int teamACenterLane = 0;
    int teamARightLane = 0;
    int teamBLeftLane = 0;
    int teamBCenterLane = 0;
    int teamBRightLane = 0;
    std::string teamABlockHeight = "UNKNOWN";
    std::string teamBBlockHeight = "UNKNOWN";
    double teamAWidthM = 0.0;
    double teamALengthM = 0.0;
    double teamBWidthM = 0.0;
    double teamBLengthM = 0.0;
    int attackingTeamProbable = -1;
    int defendingTeamProbable = -1;
};

class TeamTacticalAnalyzer {
public:
    TeamTacticalFrame analyze(const std::vector<Track>& players, const BallState& ball) const;

private:
    void countZones(const cv::Point2f& p, bool teamAttacksRight,
                    int& defThird, int& midThird, int& attThird,
                    int& leftLane, int& centerLane, int& rightLane) const;
    std::string blockHeight(const std::vector<cv::Point2f>& points, bool teamAttacksRight) const;
    void widthLength(const std::vector<cv::Point2f>& points, double& width, double& length) const;
};
