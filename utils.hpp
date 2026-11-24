#pragma once
#include "header.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <ctime>
#include <iomanip>
#include <algorithm>

// Μετατροπή ημερομηνίας "YYYY-MM-DD" σε UTC
inline int64_t dateToUnixTimestamp(const std::string& date_str, bool end_of_day = false) {
    std::tm tm = {};
    std::istringstream ss(date_str);
    ss >> std::get_time(&tm, "%Y-%m-%d");
    if (end_of_day) {
        tm.tm_hour = 23;
        tm.tm_min = 59;
        tm.tm_sec = 59;
    }
#ifdef _WIN32
    return static_cast<int64_t>(_mkgmtime(&tm));
#else
    return static_cast<int64_t>(timegm(&tm));
#endif
}

inline std::vector<ReviewPoint> loadNumericCSV(const std::string& filename) {
    std::vector<ReviewPoint> points;
    points.reserve(570000); // Προδέσμευση μνήμης για ταχύτητα

    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open " << filename << "\n";
        return points;
    }

    std::string line;
    std::getline(file, line); 

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        ReviewPoint p;

        // Στήλες: Id, Score, Time, HelpfulnessNumerator, HelpfulnessDenominator
        std::getline(ss, token, ','); p.id = std::stoll(token);
        std::getline(ss, token, ','); p.coords[0] = std::stoll(token); // d1: Score
        std::getline(ss, token, ','); p.coords[1] = std::stoll(token); // d2: Time
        std::getline(ss, token, ','); p.coords[2] = std::stoll(token); // d3: HelpfulnessNumerator
        std::getline(ss, token, ','); p.coords[3] = std::stoll(token); // d4: HelpfulnessDenominator

        points.push_back(p);
    }
    return points;
}

inline std::vector<int64_t> bruteForceRangeSearch(const std::vector<ReviewPoint>& points, const RangeQuery& query) {
    std::vector<int64_t> results;
    for (const auto& p : points) {
        bool inside = true;
        for (int d = 0; d < 4; ++d) {
            if (p.coords[d] < query.min_bounds[d] || p.coords[d] > query.max_bounds[d]) {
                inside = false;
                break;
            }
        }
        if (inside) results.push_back(p.id);
    }
    return results;
}