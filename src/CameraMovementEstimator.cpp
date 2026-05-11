#include "CameraMovementEstimator.hpp"

#include "BBoxUtils.hpp"

cv::Mat CameraMovementEstimator::buildFeatureMask(const cv::Size& size) const {
    cv::Mat mask(size, CV_8UC1, cv::Scalar(0));
    if (size.width <= 0 || size.height <= 0) return mask;

    // Broadcast pans are easier to estimate from stable borders than from the moving
    // player cluster in the center, so the mask prioritizes the lateral bands.
    cv::rectangle(mask, cv::Rect(0, 0, std::min(20, size.width), size.height), cv::Scalar(255), cv::FILLED);
    const int xStart = std::min(900, std::max(0, size.width - 1));
    const int xEnd = std::min(1050, size.width);
    if (xEnd > xStart) {
        cv::rectangle(mask, cv::Rect(xStart, 0, xEnd - xStart, size.height), cv::Scalar(255), cv::FILLED);
    }
    return mask;
}

cv::Point2f CameraMovementEstimator::estimateDelta(const cv::Mat& previousFrame, const cv::Mat& currentFrame) const {
    if (previousFrame.empty() || currentFrame.empty() || previousFrame.size() != currentFrame.size()) {
        return cv::Point2f(0.0f, 0.0f);
    }

    cv::Mat oldGray, newGray;
    cv::cvtColor(previousFrame, oldGray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(currentFrame, newGray, cv::COLOR_BGR2GRAY);

    // Lucas-Kanade optical flow is enough here because we only need a global camera
    // delta, not dense motion for every pixel.
    std::vector<cv::Point2f> oldFeatures;
    cv::goodFeaturesToTrack(oldGray, oldFeatures, 100, 0.3, 3, buildFeatureMask(oldGray.size()), 7);
    if (oldFeatures.empty()) return cv::Point2f(0.0f, 0.0f);

    std::vector<cv::Point2f> newFeatures;
    std::vector<unsigned char> status;
    std::vector<float> error;
    cv::calcOpticalFlowPyrLK(
        oldGray,
        newGray,
        oldFeatures,
        newFeatures,
        status,
        error,
        cv::Size(15, 15),
        2,
        cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 10, 0.03));

    double maxDistance = 0.0;
    cv::Point2f movement(0.0f, 0.0f);
    for (size_t i = 0; i < newFeatures.size() && i < oldFeatures.size(); ++i) {
        if (!status[i]) continue;
        const cv::Point2f delta = BBoxUtils::measureXYDistance(oldFeatures[i], newFeatures[i]);
        const double distance = BBoxUtils::measureDistance(oldFeatures[i], newFeatures[i]);
        if (distance > maxDistance) {
            maxDistance = distance;
            movement = delta;
        }
    }

    return maxDistance > 5.0 ? movement : cv::Point2f(0.0f, 0.0f);
}
