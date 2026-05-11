#pragma once

#include <opencv2/opencv.hpp>

#include <stdexcept>
#include <string>
#include <vector>

class VideoUtils {
public:
    static std::vector<cv::Mat> readVideo(const std::string& videoPath) {
        cv::VideoCapture cap(videoPath);
        if (!cap.isOpened()) {
            throw std::runtime_error("No se pudo abrir el video: " + videoPath);
        }

        std::vector<cv::Mat> frames;
        cv::Mat frame;
        while (cap.read(frame)) {
            frames.push_back(frame.clone());
        }
        return frames;
    }

    static void saveVideo(const std::vector<cv::Mat>& frames,
                          const std::string& outputPath,
                          double fps = 24.0) {
        if (frames.empty()) {
            throw std::runtime_error("No hay frames para guardar.");
        }

        cv::VideoWriter writer(
            outputPath,
            cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
            fps,
            cv::Size(frames[0].cols, frames[0].rows));

        if (!writer.isOpened()) {
            throw std::runtime_error("No se pudo crear el video de salida: " + outputPath);
        }

        for (const auto& frame : frames) {
            writer.write(frame);
        }
    }
};
