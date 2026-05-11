#include "YoloOnnxDetector.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

bool YoloOnnxDetector::load(const std::string& modelPath) {
    try {
        net_ = cv::dnn::readNetFromONNX(modelPath);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    } catch (const cv::Exception& e) {
        std::cerr << "[ERROR] No se pudo cargar YOLO ONNX: " << e.what() << std::endl;
        net_ = cv::dnn::Net();
    }
    return ready();
}

ObjectClass YoloOnnxDetector::mapClass(int classId, int classCount) const {
    if (classCount > 10) {
        // COCO-like models separate person and sports ball, but they do not
        // provide a dedicated referee class for football analysis.
        if (classId == 0) return ObjectClass::Player;
        if (classId == 32) return ObjectClass::Ball;
        return ObjectClass::Unknown;
    }
    if (classCount == 4) {
        // Custom football model exported as: 0=ball, 1=goalkeeper, 2=player, 3=referee.
        if (classId == 0) return ObjectClass::Ball;
        if (classId == 1 || classId == 2) return ObjectClass::Player;
        if (classId == 3) return ObjectClass::Referee;
    }
    if (classCount == 3) {
        if (classId == 0) return ObjectClass::Player;
        if (classId == 1) return ObjectClass::Referee;
        if (classId == 2) return ObjectClass::Ball;
    }
    return classId == 0 ? ObjectClass::Player : ObjectClass::Unknown;
}

std::vector<Detection> YoloOnnxDetector::detect(const cv::Mat& frame, float confThreshold, float nmsThreshold) {
    std::vector<Detection> detections;
    if (!ready() || frame.empty()) return detections;

    cv::Mat blob;
    cv::dnn::blobFromImage(frame, blob, 1.0 / 255.0, cv::Size(inputSize_, inputSize_), cv::Scalar(), true, false);
    net_.setInput(blob);

    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());
    if (outputs.empty()) return detections;

    cv::Mat out = outputs[0];
    if (out.dims == 3 && out.size[1] < out.size[2]) {
        out = out.reshape(1, out.size[1]);
        cv::transpose(out, out);
    } else if (out.dims == 3) {
        out = out.reshape(1, out.size[1]);
    }

    const int rows = out.rows;
    const int cols = out.cols;
    if (cols < 5) return detections;

    // Detection is intentionally generic here. The football-specific filtering
    // happens later in `main.cpp`, where we still know the frame context.
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    const float xScale = static_cast<float>(frame.cols) / static_cast<float>(inputSize_);
    const float yScale = static_cast<float>(frame.rows) / static_cast<float>(inputSize_);
    const int classCount = cols - 4;

    for (int i = 0; i < rows; ++i) {
        const float* row = out.ptr<float>(i);
        int bestClass = 0;
        float bestScore = row[4];
        if (classCount > 1) {
            bestScore = 0.0f;
            for (int c = 4; c < cols; ++c) {
                if (row[c] > bestScore) {
                    bestScore = row[c];
                    bestClass = c - 4;
                }
            }
        }
        if (bestScore < confThreshold) continue;

        const float cx = row[0] * xScale;
        const float cy = row[1] * yScale;
        const float w = row[2] * xScale;
        const float h = row[3] * yScale;
        cv::Rect box(
            static_cast<int>(std::round(cx - w / 2.0f)),
            static_cast<int>(std::round(cy - h / 2.0f)),
            static_cast<int>(std::round(w)),
            static_cast<int>(std::round(h)));
        box &= cv::Rect(0, 0, frame.cols, frame.rows);
        if (box.area() <= 0) continue;

        boxes.push_back(box);
        scores.push_back(bestScore);
        classIds.push_back(bestClass);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, confThreshold, nmsThreshold, keep);
    for (int idx : keep) {
        Detection det;
        det.bbox = boxes[idx];
        det.score = scores[idx];
        det.cls = mapClass(classIds[idx], classCount);
        detections.push_back(det);
    }

    return detections;
}
