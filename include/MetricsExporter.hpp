#pragma once

#include "FootballTypes.hpp"

#include <fstream>

class MetricsExporter {
public:
    bool open(const std::string& path);
    void write(const FrameMetrics& metrics, const std::vector<Track>& players);
    void close();

private:
    std::ofstream file_;
};
