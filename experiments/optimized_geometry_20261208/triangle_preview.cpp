// Orthographic two-sided triangle rasterization. Depth increases toward the camera.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void rasterize(const float* vertices, const int32_t* faces, int triangles,
                          int size, float* depth, int32_t* face_image, float* bary) {
    for (int face = 0; face < triangles; ++face) {
        const float* a = vertices + 3 * faces[3 * face];
        const float* b = vertices + 3 * faces[3 * face + 1];
        const float* c = vertices + 3 * faces[3 * face + 2];
        const float ux = b[0] - a[0], uy = b[1] - a[1];
        const float vx = c[0] - a[0], vy = c[1] - a[1];
        const float area = ux * vy - uy * vx;
        if (std::abs(area) < 1e-8f) continue;
        const float inv_area = 1.0f / area;
        const int xmin = std::max(0, int(std::ceil(std::min({a[0], b[0], c[0]}) - .5f)));
        const int xmax = std::min(size - 1, int(std::floor(std::max({a[0], b[0], c[0]}) - .5f)));
        const int ymin = std::max(0, int(std::ceil(std::min({a[1], b[1], c[1]}) - .5f)));
        const int ymax = std::min(size - 1, int(std::floor(std::max({a[1], b[1], c[1]}) - .5f)));
        for (int y = ymin; y <= ymax; ++y) {
            const float dy = y + .5f - a[1];
            for (int x = xmin; x <= xmax; ++x) {
                const float dx = x + .5f - a[0];
                const float wb = (dx * vy - dy * vx) * inv_area;
                const float wc = (ux * dy - uy * dx) * inv_area;
                const float wa = 1.f - wb - wc;
                if (wa < -1e-6f || wb < -1e-6f || wc < -1e-6f) continue;
                const int i = y * size + x;
                const float z = wa * a[2] + wb * b[2] + wc * c[2];
                if (z <= depth[i]) continue;
                depth[i] = z;
                face_image[i] = face;
                bary[2*i] = wb;
                bary[2*i + 1] = wc;
            }
        }
    }
}
