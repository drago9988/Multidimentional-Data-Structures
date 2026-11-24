#pragma once
#include <array>
#include <vector>
#include <cstdint>
#include <string>

// Κάθε εγγραφή του numeric_reviews.csv
struct ReviewPoint {
    int64_t id;
    std::array<int64_t, 4> coords; // [0]: Score, [1]: Time, [2]: HelpNum, [3]: HelpDenom
};

// Ορθογώνιο ερώτημα εύρους (4D Bounding Box)
struct RangeQuery {
    std::array<int64_t, 4> min_bounds; 
    std::array<int64_t, 4> max_bounds; 
};

// Κοινό Interface για όλες τις δομές (k-d, Quad, Range, R-Tree)
class SpatialIndex {
public:
    virtual ~SpatialIndex() = default;
    virtual void build(const std::vector<ReviewPoint>& points) = 0;
    virtual void insert(const ReviewPoint& point) = 0;
    virtual bool remove(int64_t id, const std::array<int64_t, 4>& coords) = 0;
    virtual bool update(int64_t id, const std::array<int64_t, 4>& old_coords, const std::array<int64_t, 4>& new_coords) = 0;
    virtual std::vector<int64_t> rangeSearch(const RangeQuery& query) const = 0;
    virtual size_t getMemoryUsageBytes() const = 0;
};