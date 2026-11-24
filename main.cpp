#include <iostream>
#include <chrono>
#include <algorithm>
#include "header.hpp"
#include "utils.hpp"
#include "k-dTrees.hpp"
#include "QuadTree4D.hpp"

void evaluateIndex(const std::string& name, SpatialIndex& index,
                   const std::vector<ReviewPoint>& points,
                   const RangeQuery& q,
                   const std::vector<int64_t>& expected_ids) {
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

    //Insert / Update / Delete Benchmark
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

    std::cout << " " << name << "\n";
    std::cout << "Build Time:   " << build_ms << " ms\n";
    std::cout << "Memory Usage: " << index.getMemoryUsageBytes() / (1024.0 * 1024.0) << " MB\n";
    std::cout << "Query Time:   " << query_ms << " ms (Found: " << res.size() << ")\n";
    std::cout << "1000 Inserts: " << insert_ms << " ms | Updates: " << update_ms << " ms | Deletes: " << delete_ms << " ms\n";
    std::cout << "Correctness:  " << (match && dynamic_ok ? "PASSED (100% Match)" : "FAILED") << "\n\n";
}

int main() {
    std::cout << "Loading dataset...\n";
    auto points = loadNumericCSV("numeric_reviews.csv");
    std::cout << "Loaded " << points.size() << " reviews.\n\n";
    if (points.empty()) return 1;

    RangeQuery q;
    q.min_bounds = {4, dateToUnixTimestamp("2008-01-01", false), 10, 0};
    q.max_bounds = {5, dateToUnixTimestamp("2012-12-31", true), 1000000, 30};

    auto bf_res = bruteForceRangeSearch(points, q);
    std::sort(bf_res.begin(), bf_res.end());

    KDTree kdtree;
    QuadTree4D quadtree;

    evaluateIndex("4D k-d Tree", kdtree, points, q, bf_res);
    evaluateIndex("4D Quad Tree (16-way)", quadtree, points, q, bf_res);

    return 0;
}