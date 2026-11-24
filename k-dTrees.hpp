#pragma once
#include "header.hpp"
#include <algorithm>

class KDTree : public SpatialIndex {
private:
    struct Node {
        ReviewPoint point;
        Node* left = nullptr;
        Node* right = nullptr;
        bool is_deleted = false;

        Node(const ReviewPoint& p) : point(p) {}
    };

    Node* root = nullptr;
    size_t node_count = 0;

    // Αναδρομική κατασκευή O(NlogN) με εύρεση median 
    Node* buildRecursive(std::vector<ReviewPoint>& pts, int start, int end, int depth) {
        if (start >= end) return nullptr;

        int axis = depth % 4;
        int mid = start + (end - start) / 2;

        std::nth_element(pts.begin() + start, pts.begin() + mid, pts.begin() + end,
            [axis](const ReviewPoint& a, const ReviewPoint& b) {
                return a.coords[axis] < b.coords[axis];
            });

        Node* node = new Node(pts[mid]);
        node_count++;

        node->left = buildRecursive(pts, start, mid, depth + 1);
        node->right = buildRecursive(pts, mid + 1, end, depth + 1);
        return node;
    }

    Node* insertRecursive(Node* node, const ReviewPoint& point, int depth) {
        if (!node) {
            node_count++;
            return new Node(point);
        }

        if (node->is_deleted && node->point.id == point.id && node->point.coords == point.coords) {
            node->is_deleted = false;
            return node;
        }

        int axis = depth % 4;
        if (point.coords[axis] < node->point.coords[axis]) {
            node->left = insertRecursive(node->left, point, depth + 1);
        } else {
            node->right = insertRecursive(node->right, point, depth + 1);
        }
        return node;
    }

    // Lazy deletion
    bool removeRecursive(Node* node, int64_t id, const std::array<int64_t, 4>& coords, int depth) {
        if (!node) return false;

        if (!node->is_deleted && node->point.id == id && node->point.coords == coords) {
            node->is_deleted = true;
            return true;
        }

        int axis = depth % 4;
        if (coords[axis] < node->point.coords[axis]) {
            return removeRecursive(node->left, id, coords, depth + 1);
        } else {
            return removeRecursive(node->right, id, coords, depth + 1);
        }
    }

    void rangeSearchRecursive(Node* node, const RangeQuery& query, int depth, std::vector<int64_t>& results) const {
        if (!node) return;

        // Έλεγχος αν ο τρέχων κόμβος πέφτει μέσα στο 4D ορθογώνιο
        if (!node->is_deleted) {
            bool inside = true;
            for (int d = 0; d < 4; ++d) {
                if (node->point.coords[d] < query.min_bounds[d] || node->point.coords[d] > query.max_bounds[d]) {
                    inside = false;
                    break;
                }
            }
            if (inside) {
                results.push_back(node->point.id);
            }
        }

        // Pruning & Αναδρομή στα υποδέντρα
        int axis = depth % 4;
        if (query.min_bounds[axis] <= node->point.coords[axis]) {
            rangeSearchRecursive(node->left, query, depth + 1, results);
        }
        if (query.max_bounds[axis] >= node->point.coords[axis]) {
            rangeSearchRecursive(node->right, query, depth + 1, results);
        }
    }

    void clearRecursive(Node* node) {
        if (!node) return;
        clearRecursive(node->left);
        clearRecursive(node->right);
        delete node;
    }

public:
    ~KDTree() override {
        clearRecursive(root);
    }

    void build(const std::vector<ReviewPoint>& points) override {
        clearRecursive(root);
        root = nullptr;
        node_count = 0;
        std::vector<ReviewPoint> copy_pts = points;
        root = buildRecursive(copy_pts, 0, static_cast<int>(copy_pts.size()), 0);
    }

    void insert(const ReviewPoint& point) override {
        root = insertRecursive(root, point, 0);
    }

    bool remove(int64_t id, const std::array<int64_t, 4>& coords) override {
        return removeRecursive(root, id, coords, 0);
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
        rangeSearchRecursive(root, query, 0, results);
        return results;
    }

    size_t getMemoryUsageBytes() const override {
        return node_count * sizeof(Node);
    }
};