#pragma once

#include <opencv2/opencv.hpp>

#include <vector>

float computeIoU(const cv::Rect& a, const cv::Rect& b);

std::vector<int> applyNms(const std::vector<cv::Rect>& boxes,
                          const std::vector<float>& scores,
                          float iouThreshold);
