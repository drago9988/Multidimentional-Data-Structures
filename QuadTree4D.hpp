#pragma once
#include "header.hpp"
#include <array>
#include <vector>
#include <algorithm>
#include <limits>

class QuadTree4D : public SpatialIndex {
private:
    static constexpr size_t BUCKET_CAPACITY = 32;
    static constexpr int MAX_DEPTH = 20;

    struct Node {
        std::array<int64_t, 4> min_bounds;
        std::array<int64_t, 4> max_bounds;
        std::vector<ReviewPoint> points;
        std::array<Node*, 16> children{};
        bool is_leaf = true;

        Node(const std::array<int64_t, 4>& min_b, const std::array<int64_t, 4>& max_b)
            : min_bounds(min_b), max_bounds(max_b) {
            children.fill(nullptr);
        }
    };

    Node* root = nullptr;
    size_t node_count = 0;
    size_t stored_points_count = 0;

    // Υπολογισμός του index (0..15) του παιδιού με bitmasking
    int getChildIndex(const std::array<int64_t, 4>& coords, const std::array<int64_t, 4>& mid) const {
        int index = 0;
        for (int d = 0; d < 4; ++d) {
            if (coords[d] >= mid[d]) {
                index |= (1 << d);
            }
        }
        return index;
    }

    // Έλεγχος αν δύο 4D ορθογώνια τέμνονται
    bool intersects(const std::array<int64_t, 4>& minA, const std::array<int64_t, 4>& maxA,
                    const std::array<int64_t, 4>& minB, const std::array<int64_t, 4>& maxB) const {
        for (int d = 0; d < 4; ++d) {
            if (maxA[d] < minB[d] || minA[d] > maxB[d]) {
                return false;
            }
        }
        return true;
    }

    // Έλεγχος αν ένα σημείο βρίσκεται μέσα σε ένα RangeQuery
    bool containsPoint(const RangeQuery& query, const std::array<int64_t, 4>& coords) const {
        for (int d = 0; d < 4; ++d) {
            if (coords[d] < query.min_bounds[d] || coords[d] > query.max_bounds[d]) {
                return false;
            }
        }
        return true;
    }

    // Διάσπαση φύλλου σε 16 υπο-περιοχές
    void subdivide(Node* node, int depth) {
        std::array<int64_t, 4> mid;
        for (int d = 0; d < 4; ++d) {
            mid[d] = node->min_bounds[d] + (node->max_bounds[d] - node->min_bounds[d]) / 2;
        }

        bool can_split = false;
        for (int d = 0; d < 4; ++d) {
            if (node->min_bounds[d] < node->max_bounds[d]) {
                can_split = true;
                break;
            }
        }
        if (!can_split) return;

        node->is_leaf = false;
        std::vector<ReviewPoint> old_points = std::move(node->points);
        node->points.clear();
        node->points.shrink_to_fit();

        for (const auto& p : old_points) {
            int idx = getChildIndex(p.coords, mid);
            if (!node->children[idx]) {
                std::array<int64_t, 4> child_min, child_max;
                for (int d = 0; d < 4; ++d) {
                    if (idx & (1 << d)) {
                        child_min[d] = mid[d];
                        child_max[d] = node->max_bounds[d];
                    } else {
                        child_min[d] = node->min_bounds[d];
                        // Αν min == mid, κρατάμε το mid για να μην αντιστραφούν τα όρια
                        child_max[d] = (mid[d] > node->min_bounds[d]) ? (mid[d] - 1) : mid[d];
                    }
                }
                node->children[idx] = new Node(child_min, child_max);
                node_count++;
            }
            insertRecursive(node->children[idx], p, depth + 1);
        }
    }

    void insertRecursive(Node* node, const ReviewPoint& point, int depth) {
        if (node->is_leaf) {
            node->points.push_back(point);
            if (node->points.size() > BUCKET_CAPACITY && depth < MAX_DEPTH) {
                subdivide(node, depth);
            }
            return;
        }

        std::array<int64_t, 4> mid;
        for (int d = 0; d < 4; ++d) {
            mid[d] = node->min_bounds[d] + (node->max_bounds[d] - node->min_bounds[d]) / 2;
        }

        int idx = getChildIndex(point.coords, mid);
        if (!node->children[idx]) {
            std::array<int64_t, 4> child_min, child_max;
            for (int d = 0; d < 4; ++d) {
                if (idx & (1 << d)) {
                    child_min[d] = mid[d];
                    child_max[d] = node->max_bounds[d];
                } else {
                    child_min[d] = node->min_bounds[d];
                    child_max[d] = (mid[d] > node->min_bounds[d]) ? (mid[d] - 1) : mid[d];
                }
            }
            node->children[idx] = new Node(child_min, child_max);
            node_count++;
        }
        insertRecursive(node->children[idx], point, depth + 1);
    }

    bool removeRecursive(Node* node, int64_t id, const std::array<int64_t, 4>& coords) {
        if (!node) return false;

        if (node->is_leaf) {
            for (size_t i = 0; i < node->points.size(); ++i) {
                if (node->points[i].id == id && node->points[i].coords == coords) {
                    node->points[i] = node->points.back();
                    node->points.pop_back();
                    stored_points_count--;
                    return true;
                }
            }
            return false;
        }

        std::array<int64_t, 4> mid;
        for (int d = 0; d < 4; ++d) {
            mid[d] = node->min_bounds[d] + (node->max_bounds[d] - node->min_bounds[d]) / 2;
        }
        int idx = getChildIndex(coords, mid);
        return removeRecursive(node->children[idx], id, coords);
    }

    void rangeSearchRecursive(Node* node, const RangeQuery& query, std::vector<int64_t>& results) const {
        if (!node) return;

        // Pruning: αν το bounding box του κόμβου δεν τέμνεται με το query, σταματάμε
        if (!intersects(node->min_bounds, node->max_bounds, query.min_bounds, query.max_bounds)) {
            return;
        }

        if (node->is_leaf) {
            for (const auto& p : node->points) {
                if (containsPoint(query, p.coords)) {
                    results.push_back(p.id);
                }
            }
            return;
        }

        for (int i = 0; i < 16; ++i) {
            if (node->children[i]) {
                rangeSearchRecursive(node->children[i], query, results);
            }
        }
    }

    void clearRecursive(Node* node) {
        if (!node) return;
        for (int i = 0; i < 16; ++i) {
            clearRecursive(node->children[i]);
        }
        delete node;
    }

public:
    ~QuadTree4D() override {
        clearRecursive(root);
    }

    void build(const std::vector<ReviewPoint>& points) override {
        clearRecursive(root);
        root = nullptr;
        node_count = 0;
        stored_points_count = 0;

        if (points.empty()) return;

        // Υπολογισμός συνολικών ορίων (με περιθώριο για μελλοντικά inserts)
        std::array<int64_t, 4> global_min = points[0].coords;
        std::array<int64_t, 4> global_max = points[0].coords;

        for (const auto& p : points) {
            for (int d = 0; d < 4; ++d) {
                if (p.coords[d] < global_min[d]) global_min[d] = p.coords[d];
                if (p.coords[d] > global_max[d]) global_max[d] = p.coords[d];
            }
        }

        // Επέκταση ορίων για ασφαλή future inserts
        global_min[0] = 0; global_max[0] = 10;              // Score
        global_min[1] = 0; global_max[1] = 2500000000LL;    // Time
        global_min[2] = 0; global_max[2] = std::max<int64_t>(10000, global_max[2] * 2);
        global_min[3] = 0; global_max[3] = std::max<int64_t>(10000, global_max[3] * 2);

        root = new Node(global_min, global_max);
        node_count = 1;

        for (const auto& p : points) {
            insert(p);
        }
    }

    void insert(const ReviewPoint& point) override {
        if (!root) {
            std::array<int64_t, 4> min_b = {0, 0, 0, 0};
            std::array<int64_t, 4> max_b = {10, 2500000000LL, 100000, 100000};
            root = new Node(min_b, max_b);
            node_count = 1;
        }
        insertRecursive(root, point, 0);
        stored_points_count++;
    }

    bool remove(int64_t id, const std::array<int64_t, 4>& coords) override {
        return removeRecursive(root, id, coords);
    }

    bool update(int64_t id, const std::array<int64_t, 4>& old_coords, const std::array<int64_t, 4>& new_coords) override {
        if (remove(id, old_coords)) {
            insert(ReviewPoint{id, new_coords});
            return true;
        }
        return false;
    }

    std::vector<int64_t> rangeSearch(const RangeQuery& query) const override {
        std::vector<int64_t> results;
        rangeSearchRecursive(root, query, results);
        return results;
    }

    size_t getMemoryUsageBytes() const override {
        return node_count * sizeof(Node) + stored_points_count * sizeof(ReviewPoint);
    }
};