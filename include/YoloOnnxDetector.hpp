#pragma once

#include "FootballTypes.hpp"

#include <opencv2/dnn.hpp>

class YoloOnnxDetector {
public:
    bool load(const std::string& modelPath);
    std::vector<Detection> detect(const cv::Mat& frame, float confThreshold, float nmsThreshold = 0.45f);
    bool ready() const { return !net_.empty(); }

private:
    ObjectClass mapClass(int classId, int classCount) const;

    cv::dnn::Net net_;
    int inputSize_ = 640;
};
