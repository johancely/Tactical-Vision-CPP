#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

enum class ObjectClass {
    Player,
    Referee,
    Ball,
    Unknown
};

struct Detection {
    cv::Rect bbox;
    float score = 0.0f;
    ObjectClass cls = ObjectClass::Unknown;
};

struct Track {
    int id = -1;
    cv::Rect bbox;
    cv::Point2f imageFoot = cv::Point2f(-1.0f, -1.0f);
    cv::Point2f fieldPos = cv::Point2f(-1.0f, -1.0f);
    bool hasField = false;
    int team = -1;
    float speedKmh = 0.0f;
    float distanceM = 0.0f;
    int age = 0;
};

struct BallState {
    bool visible = false;
    bool stable = false;
    cv::Rect bbox;
    cv::Point2f imagePos = cv::Point2f(-1.0f, -1.0f);
    cv::Point2f fieldPos = cv::Point2f(-1.0f, -1.0f);
    bool hasField = false;
    float confidence = 0.0f;
    std::string confidenceLabel = "LOW";
    int falseCandidatesCount = 0;
};

struct PossessionState {
    int team = -1;
    int ownerId = -1;
    float distanceM = -1.0f;
    int framesTeamA = 0;
    int framesTeamB = 0;
    float pctA = 0.0f;
    float pctB = 0.0f;
};

struct FrameMetrics {
    int frame = 0;
    double timestampSec = 0.0;
    int teamACount = 0;
    int teamBCount = 0;
    int refereeCount = 0;
    cv::Point2f cameraMotion = cv::Point2f(0.0f, 0.0f);
    PossessionState possession;
    BallState ball;
    int refereeFalseCandidatesCount = 0;
    float refereeConfidence = 0.0f;
    int validFieldPoints = 0;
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
    int teamAHeatPeakRow = -1;
    int teamAHeatPeakCol = -1;
    int teamBHeatPeakRow = -1;
    int teamBHeatPeakCol = -1;
    double teamAHeatDensity = 0.0;
    double teamBHeatDensity = 0.0;
    int attackingTeamProbable = -1;
    int defendingTeamProbable = -1;
};
