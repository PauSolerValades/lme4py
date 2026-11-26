// Read binary array fixtures (format: tests/fixtures/README.md) for C++ tests.
// Dense arrays come back as std::vector (column-major, as R); sparse matrices
// as Eigen::SparseMatrix<double> (column-major CSC, explicit zeros kept).
#ifndef LME4_TEST_FIXTURE_IO_H
#define LME4_TEST_FIXTURE_IO_H

#include <Eigen/Sparse>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Fixture {
    std::string dir;
    std::map<std::string, std::vector<long>> dims;  // name -> shape (dtype dropped)

    explicit Fixture(const std::string &d) : dir(d) {
        std::ifstream in(dir + "/manifest.txt");
        if (!in) throw std::runtime_error("no manifest in " + dir);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string name, dtype; long v; std::vector<long> shape;
            ss >> name >> dtype;
            while (ss >> v) shape.push_back(v);
            dims[name] = shape;
        }
    }
    long size(const std::string &name) const {
        auto it = dims.find(name);
        if (it == dims.end()) throw std::runtime_error("not in manifest: " + name);
        long n = 1; for (long d : it->second) n *= d;
        return n;
    }
    template <typename T> std::vector<T> read(const std::string &name, const char *ext) const {
        static_assert(sizeof(double) == 8 && sizeof(int32_t) == 4, "f8/i4 sizes");
        long n = size(name);
        std::vector<T> v(n);
        std::string path = dir + "/" + name + "." + ext;
        FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        size_t got = std::fread(v.data(), sizeof(T), n, f);
        bool extra = std::fgetc(f) != EOF;
        std::fclose(f);
        if ((long) got != n || extra) throw std::runtime_error("size mismatch: " + path);
        return v;  // little-endian files; this test host is little-endian (x86_64)
    }
    std::vector<double>  f8(const std::string &n) const { return read<double>(n, "f8"); }
    std::vector<int32_t> i4(const std::string &n) const { return read<int32_t>(n, "i4"); }

    Eigen::SparseMatrix<double> csc(const std::string &name) const {
        auto x = f8(name + ".x"); auto i = i4(name + ".i"); auto p = i4(name + ".p");
        const std::vector<long> &d = dims.at(name);
        Eigen::Map<const Eigen::SparseMatrix<double, Eigen::ColMajor, int>> m(
            d[0], d[1], (Eigen::Index) x.size(), p.data(), i.data(), x.data());
        return Eigen::SparseMatrix<double>(m);  // copy keeps stored (incl. zero) entries
    }
};

#endif
