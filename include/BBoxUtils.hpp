#pragma once

#include <opencv2/opencv.hpp>

#include <cmath>

namespace BBoxUtils {

inline cv::Point2f getCenterOfBBox(const cv::Rect& bbox) {
    return cv::Point2f(bbox.x + bbox.width / 2.0f, bbox.y + bbox.height / 2.0f);
}

inline float getBBoxWidth(const cv::Rect& bbox) {
    return static_cast<float>(bbox.width);
}

inline double measureDistance(const cv::Point2f& p1, const cv::Point2f& p2) {
    const double dx = p1.x - p2.x;
    const double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

inline cv::Point2f measureXYDistance(const cv::Point2f& p1, const cv::Point2f& p2) {
    return cv::Point2f(p1.x - p2.x, p1.y - p2.y);
}

inline cv::Point2f getFootPosition(const cv::Rect& bbox) {
    return cv::Point2f(bbox.x + bbox.width / 2.0f, static_cast<float>(bbox.y + bbox.height));
}

}  // namespace BBoxUtils
