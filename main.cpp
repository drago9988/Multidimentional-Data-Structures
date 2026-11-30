#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <cctype>
#include "header.hpp"
#include "utils.hpp"
#include "k-dTrees.hpp"
#include "QuadTree4D.hpp"

// Make name OS-safe, "4D k-d Tree"->"4d_k_d_tree"
std::string sanitizeFilename(const std::string& name) {
    std::string clean;
    for (char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            clean += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        } else if (c == ' ' || c == '-') {
            clean += '_';
            // make spaces or - into _
        }
    }
    return clean;
}

void evaluateIndex(const std::string& name, SpatialIndex& index,
                   const std::vector<ReviewPoint>& points,
                   const RangeQuery& q,
                   const std::vector<int64_t>& expected_ids,
                   std::ofstream& metrics_csv) {
    //Benchmark
    auto t1 = std::chrono::high_resolution_clock::now();
    index.build(points);
    auto t2 = std::chrono::high_resolution_clock::now();
    double build_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    
    //Range Query Benchmark
    t1 = std::chrono::high_resolution_clock::now();
    auto res = index.rangeSearch(q);
    t2 = std::chrono::high_resolution_clock::now();
    double query_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    
    std::sort(res.begin(), res.end());
    bool match = (res == expected_ids);

    // Export ids for each method to use with MinHash / LSH
    std::string ids_filename = "filtered_" + sanitizeFilename(name) + ".csv";
    std::ofstream ids_out(ids_filename);
    if (ids_out.is_open()) {
        ids_out << "Id\n";
        for (int64_t id : res) {
            ids_out << id << "\n";
        }
    }

    //Insert / Update / Delete Benchmarks
    t1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 1000; ++i) {
        index.insert(ReviewPoint{9000000 + i, {5, 1300000000 + i, 15, 20}});
    }
    t2 = std::chrono::high_resolution_clock::now();
    double insert_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    t1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 1000; ++i) {
        index.update(9000000 + i, {5, 1300000000 + i, 15, 20}, {4, 1300000000 + i, 12, 20});
    }
    t2 = std::chrono::high_resolution_clock::now();
    double update_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    t1 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 1000; ++i) {
        index.remove(9000000 + i, {4, 1300000000 + i, 12, 20});
    }
    t2 = std::chrono::high_resolution_clock::now();
    double delete_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    auto after_res = index.rangeSearch(q);
    std::sort(after_res.begin(), after_res.end());
    bool dynamic_ok = (after_res == expected_ids);
    bool passed = (match && dynamic_ok);

    double mem_mb = index.getMemoryUsageBytes() / (1024.0 * 1024.0);

    // Export metrics to the consolidated CSV for plotting
    if (metrics_csv.is_open()) {
        metrics_csv << name << ","
                    << build_ms << ","
                    << mem_mb << ","
                    << query_ms << ","
                    << res.size() << ","
                    << insert_ms << ","
                    << update_ms << ","
                    << delete_ms << ","
                    << (passed ? "PASSED" : "FAILED") << "\n";
    }

    std::cout << "=== " << name << " ===\n";
    std::cout << "Build Time:   " << build_ms << " ms\n";
    std::cout << "Memory Usage: " << mem_mb << " MB\n";
    std::cout << "Query Time:   " << query_ms << " ms (Found: " << res.size() << " -> saved to " << ids_filename << ")\n";
    std::cout << "1000 Inserts: " << insert_ms << " ms | Updates: " << update_ms << " ms | Deletes: " << delete_ms << " ms\n";
    std::cout << "Correctness:  " << (passed ? "PASSED (100% Match)" : "FAILED") << "\n\n";
}

int main() {
    std::cout << "Loading dataset...\n";
    auto points = loadNumericCSV("numeric_reviews.csv");
    std::cout << "Loaded " << points.size() << " reviews.\n\n";
    if (points.empty()) return 1;

    RangeQuery q;
    q.min_bounds = {4, dateToUnixTimestamp("2008-01-01", false), 10, 0};
    q.max_bounds = {5, dateToUnixTimestamp("2012-12-31", true), 1000000, 30};

    auto t1 = std::chrono::high_resolution_clock::now();
    auto bf_res = bruteForceRangeSearch(points, q);
    auto t2 = std::chrono::high_resolution_clock::now();
    double bf_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::sort(bf_res.begin(), bf_res.end());

    // Open CSV for saving all results
    std::ofstream metrics_csv("tree_benchmarks.csv");
    metrics_csv << "Structure,Build_ms,Memory_MB,Query_ms,Found_Count,Insert_1000_ms,Update_1000_ms,Delete_1000_ms,Correctness\n";
    metrics_csv << "Brute Force Baseline,0.0," 
                << (points.size() * sizeof(ReviewPoint)) / (1024.0 * 1024.0) << ","
                << bf_ms << "," << bf_res.size() << ",0.0,0.0,0.0,BASELINE\n";

    KDTree kdtree;
    QuadTree4D quadtree;

    evaluateIndex("4D k-d Tree", kdtree, points, q, bf_res, metrics_csv);
    evaluateIndex("4D Quad Tree (16-way)", quadtree, points, q, bf_res, metrics_csv);

    metrics_csv.close();
    std::cout << "All benchmark metrics exported to tree_benchmarks.csv\n";

    return 0;
}