#include "TeamTacticalAnalyzer.hpp"

#include "BBoxUtils.hpp"

#include <algorithm>
#include <limits>

void TeamTacticalAnalyzer::countZones(const cv::Point2f& p, bool teamAttacksRight,
                                      int& defThird, int& midThird, int& attThird,
                                      int& leftLane, int& centerLane, int& rightLane) const {
    const float attackX = teamAttacksRight ? p.x : 105.0f - p.x;
    if (attackX < 35.0f) defThird++;
    else if (attackX < 70.0f) midThird++;
    else attThird++;

    if (p.y < 22.6f) leftLane++;
    else if (p.y < 45.3f) centerLane++;
    else rightLane++;
}

std::string TeamTacticalAnalyzer::blockHeight(const std::vector<cv::Point2f>& points, bool teamAttacksRight) const {
    if (points.empty()) return "UNKNOWN";

    double avg = 0.0;
    for (const auto& p : points) {
        avg += teamAttacksRight ? p.x : 105.0f - p.x;
    }
    avg /= static_cast<double>(points.size());

    if (avg < 35.0) return "LOW";
    if (avg < 70.0) return "MID";
    return "HIGH";
}

void TeamTacticalAnalyzer::widthLength(const std::vector<cv::Point2f>& points, double& width, double& length) const {
    if (points.empty()) {
        width = 0.0;
        length = 0.0;
        return;
    }

    float minX = points.front().x;
    float maxX = points.front().x;
    float minY = points.front().y;
    float maxY = points.front().y;
    for (const auto& p : points) {
        minX = std::min(minX, p.x);
        maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }
    length = maxX - minX;
    width = maxY - minY;
}

TeamTacticalFrame TeamTacticalAnalyzer::analyze(const std::vector<Track>& players, const BallState& ball) const {
    TeamTacticalFrame result;
    std::vector<cv::Point2f> teamA;
    std::vector<cv::Point2f> teamB;

    for (const auto& player : players) {
        if (!player.hasField || player.team < 0) continue;
        result.validPointsCount++;
        if (player.team == 0) {
            teamA.push_back(player.fieldPos);
            countZones(player.fieldPos, true,
                       result.teamADefThird, result.teamAMidThird, result.teamAAttThird,
                       result.teamALeftLane, result.teamACenterLane, result.teamARightLane);
        } else if (player.team == 1) {
            teamB.push_back(player.fieldPos);
            countZones(player.fieldPos, false,
                       result.teamBDefThird, result.teamBMidThird, result.teamBAttThird,
                       result.teamBLeftLane, result.teamBCenterLane, result.teamBRightLane);
        }
    }

    result.teamABlockHeight = blockHeight(teamA, true);
    result.teamBBlockHeight = blockHeight(teamB, false);
    widthLength(teamA, result.teamAWidthM, result.teamALengthM);
    widthLength(teamB, result.teamBWidthM, result.teamBLengthM);

    if (ball.visible && ball.hasField &&
        (ball.confidenceLabel == "HIGH" || ball.confidenceLabel == "MEDIUM")) {
        double minA = std::numeric_limits<double>::max();
        double minB = std::numeric_limits<double>::max();
        for (const auto& player : players) {
            if (!player.hasField) continue;
            const double distance = BBoxUtils::measureDistance(player.fieldPos, ball.fieldPos);
            if (player.team == 0) minA = std::min(minA, distance);
            if (player.team == 1) minB = std::min(minB, distance);
        }
        if (minA < minB) {
            result.attackingTeamProbable = 0;
            result.defendingTeamProbable = 1;
        } else if (minB < minA) {
            result.attackingTeamProbable = 1;
            result.defendingTeamProbable = 0;
        }
    }

    return result;
}
