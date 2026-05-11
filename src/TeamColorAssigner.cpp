#include "TeamColorAssigner.hpp"

#include <algorithm>
#include <cmath>

bool TeamColorAssigner::extractPlayerColor(const cv::Mat& frame, const cv::Rect& bbox, cv::Vec3f& bgrColor) const {
    cv::Rect box = bbox & cv::Rect(0, 0, frame.cols, frame.rows);
    if (box.width < 8 || box.height < 16) return false;

    // The top half is a better proxy for the jersey than the full bbox because it
    // reduces grass, shorts and sock contamination.
    cv::Rect topHalf(box.x, box.y, box.width, std::max(4, box.height / 2));
    cv::Mat crop = frame(topHalf).clone();
    cv::Mat samples = crop.reshape(1, crop.rows * crop.cols);
    samples.convertTo(samples, CV_32F);
    if (samples.rows < 16) return false;

    cv::Mat labels, centers;
    cv::kmeans(samples, 2, labels,
               cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 20, 0.5),
               2, cv::KMEANS_PP_CENTERS, centers);

    cv::Mat clustered = labels.reshape(1, crop.rows);
    int counts[2] = {0, 0};
    counts[clustered.at<int>(0, 0)]++;
    counts[clustered.at<int>(0, clustered.cols - 1)]++;
    counts[clustered.at<int>(clustered.rows - 1, 0)]++;
    counts[clustered.at<int>(clustered.rows - 1, clustered.cols - 1)]++;
    const int background = counts[0] >= counts[1] ? 0 : 1;
    const int player = 1 - background;

    bgrColor = cv::Vec3f(
        centers.at<float>(player, 0),
        centers.at<float>(player, 1),
        centers.at<float>(player, 2));
    return true;
}

void TeamColorAssigner::trainIfReady() {
    if (trained_ || samples_.size() < 12) return;

    // We keep the team model intentionally simple: two unsupervised color clusters
    // plus temporal voting per track to avoid one-frame jersey flips.
    cv::Mat data(static_cast<int>(samples_.size()), 3, CV_32F);
    for (int i = 0; i < data.rows; ++i) {
        data.at<float>(i, 0) = samples_[i][0];
        data.at<float>(i, 1) = samples_[i][1];
        data.at<float>(i, 2) = samples_[i][2];
    }
    cv::Mat labels, centers;
    cv::kmeans(data, 2, labels,
               cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 50, 0.1),
               3, cv::KMEANS_PP_CENTERS, centers);

    centers_[0] = cv::Vec3f(centers.at<float>(0, 0), centers.at<float>(0, 1), centers.at<float>(0, 2));
    centers_[1] = cv::Vec3f(centers.at<float>(1, 0), centers.at<float>(1, 1), centers.at<float>(1, 2));

    const float brightness0 = centers_[0][0] + centers_[0][1] + centers_[0][2];
    const float brightness1 = centers_[1][0] + centers_[1][1] + centers_[1][2];
    clusterToTeam_[brightness0 >= brightness1 ? 0 : 1] = 1;
    clusterToTeam_[brightness0 >= brightness1 ? 1 : 0] = 0;
    trained_ = true;
}

int TeamColorAssigner::vote(int trackId, int team) {
    if (team != 0 && team != 1) return -1;
    auto& history = votes_[trackId];
    history.push_back(team);
    if (history.size() > 8) history.pop_front();

    int a = 0;
    int b = 0;
    for (int value : history) {
        if (value == 0) a++;
        if (value == 1) b++;
    }
    return a >= b ? 0 : 1;
}

int TeamColorAssigner::classify(const cv::Mat& frame, const cv::Rect& bbox, int trackId) {
    cv::Vec3f color;
    if (!extractPlayerColor(frame, bbox, color)) return -1;

    const float brightness = color[0] + color[1] + color[2];
    if (!trained_) {
        samples_.push_back(color);
        trainIfReady();
        return vote(trackId, brightness > 420.0f ? 1 : 0);
    }

    auto distance = [](const cv::Vec3f& a, const cv::Vec3f& b) {
        cv::Vec3f d = a - b;
        return d.dot(d);
    };
    const int cluster = distance(color, centers_[0]) <= distance(color, centers_[1]) ? 0 : 1;
    return vote(trackId, clusterToTeam_[cluster]);
}

cv::Scalar TeamColorAssigner::colorForTeam(int team) const {
    if (team == 0) {
        int cluster = clusterToTeam_[0] == 0 ? 0 : 1;
        return cv::Scalar(centers_[cluster][0], centers_[cluster][1], centers_[cluster][2]);
    }
    if (team == 1) {
        int cluster = clusterToTeam_[0] == 1 ? 0 : 1;
        return cv::Scalar(centers_[cluster][0], centers_[cluster][1], centers_[cluster][2]);
    }
    return cv::Scalar(0, 255, 255);
}

bool TeamColorAssigner::sampleTorsoColor(const cv::Mat& frame, const cv::Rect& bbox, cv::Vec3f& bgrColor) const {
    return extractPlayerColor(frame, bbox, bgrColor);
}
