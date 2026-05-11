#include "DetectionFilters.hpp"

#include <algorithm>
#include <numeric>

float computeIoU(const cv::Rect& a, const cv::Rect& b) {
    const cv::Rect inter = a & b;
    if (inter.area() <= 0) return 0.0f;

    const float intersection = static_cast<float>(inter.area());
    const float unionArea = static_cast<float>(a.area() + b.area() - inter.area());
    if (unionArea <= 0.0f) return 0.0f;
    return intersection / unionArea;
}

std::vector<int> applyNms(const std::vector<cv::Rect>& boxes,
                          const std::vector<float>& scores,
                          float iouThreshold) {
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
        return scores[lhs] > scores[rhs];
    });

    std::vector<int> keep;
    std::vector<bool> suppressed(boxes.size(), false);
    for (size_t i = 0; i < order.size(); ++i) {
        const int current = order[i];
        if (suppressed[current]) continue;
        keep.push_back(current);
        for (size_t j = i + 1; j < order.size(); ++j) {
            const int other = order[j];
            if (suppressed[other]) continue;
            if (computeIoU(boxes[current], boxes[other]) > iouThreshold) {
                suppressed[other] = true;
            }
        }
    }

    return keep;
}
