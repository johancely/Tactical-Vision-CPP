#pragma once

#include <opencv2/opencv.hpp>

#include <optional>
#include <string>
#include <vector>

struct HomographyQuality {
    double meanErrorM = 0.0;
    double maxErrorM = 0.0;
    std::string label = "UNKNOWN";
};

class ViewTransformer {
public:
    bool load(const std::string& path);
    bool isReady() const { return !homography_.empty(); }

    std::optional<cv::Point2f> transformPoint(const cv::Point2f& imagePoint) const;
    HomographyQuality evaluateHomographyError(const std::vector<cv::Point2f>& imageCheckPoints,
                                              const std::vector<cv::Point2f>& realFieldPoints) const;

    const cv::Mat& homography() const { return homography_; }

private:
    std::vector<cv::Point2f> pixelVertices_;
    std::vector<cv::Point2f> targetVertices_;
    cv::Mat homography_;
    float fieldLength_ = 105.0f;
    float fieldWidth_ = 68.0f;
};
