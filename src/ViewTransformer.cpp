#include "ViewTransformer.hpp"

#include <algorithm>
#include <cmath>

bool ViewTransformer::load(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;

    // The homography is precomputed from real field correspondences so every
    // downstream metric can be expressed in meters instead of pixels.
    fs["homography"] >> homography_;
    fs["field_width_m"] >> fieldLength_;
    fs["field_height_m"] >> fieldWidth_;

    cv::FileNode imageNode = fs["image_points"];
    if (!imageNode.empty()) {
        pixelVertices_.clear();
        for (const auto& item : imageNode) {
            cv::Point2f p;
            item >> p;
            pixelVertices_.push_back(p);
        }
    }

    cv::FileNode fieldNode = fs["field_points"];
    if (!fieldNode.empty()) {
        targetVertices_.clear();
        for (const auto& item : fieldNode) {
            cv::Point2f p;
            item >> p;
            targetVertices_.push_back(p);
        }
    }

    return isReady();
}

std::optional<cv::Point2f> ViewTransformer::transformPoint(const cv::Point2f& imagePoint) const {
    if (!isReady() || !std::isfinite(imagePoint.x) || !std::isfinite(imagePoint.y)) return std::nullopt;

    // If calibration included a visible field polygon, we reject points outside that
    // support region before projecting them to field coordinates.
    if (pixelVertices_.size() >= 4 && cv::pointPolygonTest(pixelVertices_, imagePoint, false) < 0) {
        return std::nullopt;
    }

    std::vector<cv::Point2f> src{imagePoint};
    std::vector<cv::Point2f> dst;
    cv::perspectiveTransform(src, dst, homography_);
    if (dst.empty()) return std::nullopt;

    const cv::Point2f p = dst[0];
    if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
        p.x < -5.0f || p.x > fieldLength_ + 5.0f ||
        p.y < -5.0f || p.y > fieldWidth_ + 5.0f) {
        return std::nullopt;
    }
    return p;
}

HomographyQuality ViewTransformer::evaluateHomographyError(
    const std::vector<cv::Point2f>& imageCheckPoints,
    const std::vector<cv::Point2f>& realFieldPoints) const {
    HomographyQuality result;
    if (!isReady() || imageCheckPoints.size() != realFieldPoints.size() || imageCheckPoints.size() < 4) {
        result.label = "INVALID";
        return result;
    }

    std::vector<cv::Point2f> projected;
    cv::perspectiveTransform(imageCheckPoints, projected, homography_);

    double total = 0.0;
    double maxError = 0.0;
    for (size_t i = 0; i < projected.size(); ++i) {
        const double err = cv::norm(projected[i] - realFieldPoints[i]);
        total += err;
        maxError = std::max(maxError, err);
    }

    result.meanErrorM = total / static_cast<double>(projected.size());
    result.maxErrorM = maxError;
    if (result.meanErrorM < 2.0) result.label = "GOOD";
    else if (result.meanErrorM < 4.0) result.label = "ACCEPTABLE";
    else if (result.meanErrorM < 7.0) result.label = "POOR";
    else result.label = "INVALID";
    return result;
}
