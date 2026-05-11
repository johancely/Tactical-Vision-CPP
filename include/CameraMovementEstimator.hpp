#pragma once

#include <opencv2/opencv.hpp>

class CameraMovementEstimator {
public:
    cv::Point2f estimateDelta(const cv::Mat& previousFrame, const cv::Mat& currentFrame) const;

private:
    cv::Mat buildFeatureMask(const cv::Size& size) const;
};
