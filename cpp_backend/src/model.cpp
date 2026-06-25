#include "faceguard/model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

#include <opencv2/objdetect/face.hpp>

namespace fs = std::filesystem;

namespace faceguard {
namespace {

constexpr int kImageWidth = 80;
constexpr int kImageHeight = 80;
constexpr int kSFaceWidth = 112;
constexpr int kSFaceHeight = 112;
constexpr double kWeightPca = 0.45;
constexpr double kWeightLbp = 0.35;
constexpr double kWeightGabor = 0.20;
constexpr int kLbpCells = 16;
constexpr int kLbpBins = 59;
constexpr int kLbpKeptCells = 14;
constexpr double kAlignmentAngles[] = {0.0, -12.0, -8.0, 8.0, 12.0};

std::string jsonEscape(const std::string& value) {
    std::ostringstream out;
    for (unsigned char ch : value) {
        switch (ch) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch);
                } else {
                    out << ch;
                }
        }
    }
    return out.str();
}

std::string q(const std::string& value) {
    return "\"" + jsonEscape(value) + "\"";
}

double roundTo(double value, int digits) {
    const double p = std::pow(10.0, digits);
    return std::round(value * p) / p;
}

std::string number(double value, int digits = 6) {
    if (!std::isfinite(value)) {
        return "0";
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(digits) << value;
    std::string s = out.str();
    while (s.size() > 1 && s.back() == '0') {
        s.pop_back();
    }
    if (!s.empty() && s.back() == '.') {
        s.pop_back();
    }
    return s.empty() ? "0" : s;
}

std::optional<double> extractFirstAccuracy(const fs::path& path, const std::string& condition) {
    if (!fs::exists(path)) {
        return std::nullopt;
    }
    std::ifstream in(path);
    if (!in.is_open()) {
        return std::nullopt;
    }
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string needle = "\"condition\":\"" + condition + "\"";
    const size_t pos = content.find(needle);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    const size_t accPos = content.find("\"accuracy\":", pos);
    if (accPos == std::string::npos) {
        return std::nullopt;
    }
    const size_t start = accPos + std::string("\"accuracy\":").size();
    size_t end = start;
    while (end < content.size()) {
        const char ch = content[end];
        if ((ch >= '0' && ch <= '9') || ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'E') {
            ++end;
        } else {
            break;
        }
    }
    try {
        return std::stod(content.substr(start, end - start));
    } catch (...) {
        return std::nullopt;
    }
}

std::string timestampNow() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
    return out.str();
}

std::string strategyDisplayName(const std::string& strategy) {
    if (strategy == "identity_top3_mean") {
        return "identity_top3_mean";
    }
    return "legacy_min";
}

std::vector<unsigned char> makeUniformLbpTable() {
    std::vector<unsigned char> table(256, 58);
    int index = 0;
    for (int code = 0; code < 256; ++code) {
        int transitions = 0;
        for (int i = 0; i < 8; ++i) {
            const int a = (code >> i) & 1;
            const int b = (code >> ((i + 1) % 8)) & 1;
            transitions += (a != b);
        }
        if (transitions <= 2) {
            table[code] = static_cast<unsigned char>(index++);
        }
    }
    return table;
}

const std::vector<unsigned char>& lbpTable() {
    static const std::vector<unsigned char> table = makeUniformLbpTable();
    return table;
}

std::vector<cv::Mat> makeGaborKernels() {
    std::vector<cv::Mat> kernels;
    for (int i = 0; i < 4; ++i) {
        const double theta = CV_PI * static_cast<double>(i) / 4.0;
        cv::Mat kernel = cv::getGaborKernel(cv::Size(13, 13), 4.0, theta, 8.0, 0.55, 0.0, CV_32F);
        const double s = cv::sum(kernel)[0];
        if (std::abs(s) > 1e-6) {
            kernel /= static_cast<float>(1.5 * s);
        } else {
            kernel /= static_cast<float>(cv::norm(kernel) + 1e-6);
        }
        kernels.push_back(kernel);
    }
    return kernels;
}

const std::vector<cv::Mat>& gaborKernels() {
    static const std::vector<cv::Mat> kernels = makeGaborKernels();
    return kernels;
}

float rowDot(const cv::Mat& a, int row, const cv::Mat& b) {
    const float* pa = a.ptr<float>(row);
    const float* pb = b.ptr<float>(0);
    float sum = 0.0f;
    for (int i = 0; i < a.cols; ++i) {
        sum += pa[i] * pb[i];
    }
    return sum;
}

float cosineDistance(const cv::Mat& a, int row, const cv::Mat& b) {
    return 1.0f - rowDot(a, row, b);
}

float trimmedLbpChi2Distance(const cv::Mat& a, int row, const cv::Mat& b) {
    const float* pa = a.ptr<float>(row);
    const float* pb = b.ptr<float>(0);
    std::vector<float> cellScores;
    cellScores.reserve(kLbpCells);
    for (int cell = 0; cell < kLbpCells; ++cell) {
        float sum = 0.0f;
        const int offset = cell * kLbpBins;
        for (int i = 0; i < kLbpBins; ++i) {
            const float va = pa[offset + i];
            const float vb = pb[offset + i];
            const float diff = va - vb;
            sum += (diff * diff) / (va + vb + 1e-6f);
        }
        cellScores.push_back(0.5f * sum);
    }
    std::sort(cellScores.begin(), cellScores.end());
    const int kept = std::min<int>(kLbpKeptCells, cellScores.size());
    float sum = 0.0f;
    for (int i = 0; i < kept; ++i) {
        sum += cellScores[static_cast<size_t>(i)];
    }
    return sum * static_cast<float>(kLbpCells) / static_cast<float>(std::max(kept, 1));
}

cv::Mat normalizeRow(const cv::Mat& row) {
    cv::Mat out;
    row.convertTo(out, CV_32F);
    out /= static_cast<float>(cv::norm(out) + 1e-6);
    return out;
}

void normalizeRows(cv::Mat& mat) {
    for (int r = 0; r < mat.rows; ++r) {
        cv::Mat row = mat.row(r);
        row /= static_cast<float>(cv::norm(row) + 1e-6);
    }
}

double median(std::vector<double> values) {
    if (values.empty()) {
        return 1.0;
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1) {
        return values[n / 2];
    }
    return (values[n / 2 - 1] + values[n / 2]) * 0.5;
}

double quantile(std::vector<double> values, double qv) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double pos = qv * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<size_t>(std::floor(pos));
    const auto hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

std::string parseLabel(const fs::path& path) {
    static const std::regex re(R"((\d+)_.*)");
    std::smatch match;
    const std::string name = path.filename().string();
    if (std::regex_match(name, match, re) && match.size() > 1) {
        return match[1].str();
    }
    const std::string stem = path.stem().string();
    const auto pos = stem.find('_');
    return pos == std::string::npos ? stem : stem.substr(0, pos);
}

int parseIndex(const fs::path& path) {
    const std::string stem = path.stem().string();
    const auto pos = stem.find('_');
    if (pos == std::string::npos || pos + 1 >= stem.size()) {
        return 0;
    }
    try {
        return std::stoi(stem.substr(pos + 1));
    } catch (...) {
        return 0;
    }
}

std::vector<std::string> readStringList(const cv::FileNode& node) {
    std::vector<std::string> out;
    for (const auto& item : node) {
        out.push_back(static_cast<std::string>(item));
    }
    return out;
}

void writeStringList(cv::FileStorage& fs, const std::string& key, const std::vector<std::string>& values) {
    fs << key << "[";
    for (const auto& value : values) {
        fs << value;
    }
    fs << "]";
}

std::string base64Encode(const std::vector<unsigned char>& data) {
    static constexpr char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < data.size()) {
        const unsigned int n = (static_cast<unsigned int>(data[i]) << 16) |
                               (static_cast<unsigned int>(data[i + 1]) << 8) |
                               static_cast<unsigned int>(data[i + 2]);
        out.push_back(table[(n >> 18) & 63]);
        out.push_back(table[(n >> 12) & 63]);
        out.push_back(table[(n >> 6) & 63]);
        out.push_back(table[n & 63]);
        i += 3;
    }
    if (i < data.size()) {
        unsigned int n = static_cast<unsigned int>(data[i]) << 16;
        out.push_back(table[(n >> 18) & 63]);
        if (i + 1 < data.size()) {
            n |= static_cast<unsigned int>(data[i + 1]) << 8;
            out.push_back(table[(n >> 12) & 63]);
            out.push_back(table[(n >> 6) & 63]);
            out.push_back('=');
        } else {
            out.push_back(table[(n >> 12) & 63]);
            out.push_back('=');
            out.push_back('=');
        }
    }
    return out;
}

std::string readOptionalString(const cv::FileNode& node, const std::string& fallback = "") {
    if (node.empty()) {
        return fallback;
    }
    std::string value;
    node >> value;
    return value.empty() ? fallback : value;
}

double readOptionalDouble(const cv::FileNode& node, double fallback) {
    if (node.empty()) {
        return fallback;
    }
    double value = fallback;
    node >> value;
    return value;
}

int readOptionalInt(const cv::FileNode& node, int fallback) {
    if (node.empty()) {
        return fallback;
    }
    int value = fallback;
    node >> value;
    return value;
}

std::string imageToDataUrlLocal(const cv::Mat& grayOrBgr) {
    cv::Mat img;
    if (grayOrBgr.channels() == 1) {
        img = grayOrBgr;
    } else {
        cv::cvtColor(grayOrBgr, img, cv::COLOR_BGR2RGB);
    }
    std::vector<unsigned char> encoded;
    cv::imencode(".png", img, encoded);
    return "data:image/png;base64," + base64Encode(encoded);
}

fs::path findModelByPrefix(const fs::path& dir, const std::string& prefix) {
    if (!fs::exists(dir)) {
        return {};
    }
    std::vector<fs::path> matches;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) == 0 && entry.path().extension() == ".onnx") {
            matches.push_back(entry.path());
        }
    }
    if (matches.empty()) {
        return {};
    }
    std::sort(matches.begin(), matches.end());
    return matches.back();
}

TemplateBank cloneBank(const TemplateBank& src) {
    TemplateBank out;
    out.pca = src.pca.clone();
    out.lbp = src.lbp.clone();
    out.gabor = src.gabor.clone();
    out.embedding = src.embedding.clone();
    out.identityEmbedding = src.identityEmbedding.clone();
    out.labels = src.labels;
    out.paths = src.paths;
    out.subsets = src.subsets;
    out.identityLabels = src.identityLabels;
    return out;
}

std::string subsetNameForBank(const std::string& bank) {
    return bank == "gallery" ? "gallery" : "train";
}

}  // namespace

std::vector<FeretImageRow> FeretDataset::list(const fs::path& dataDir) const {
    if (!fs::exists(dataDir)) {
        throw std::runtime_error("FERET data directory not found: " + dataDir.string());
    }
    std::vector<FeretImageRow> rows;
    for (const auto& entry : fs::directory_iterator(dataDir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const fs::path path = entry.path();
        if (path.extension() == ".bmp") {
            rows.push_back({path, parseLabel(path), parseIndex(path)});
        }
    }
    std::sort(rows.begin(), rows.end(), [](const FeretImageRow& a, const FeretImageRow& b) {
        return a.path.filename().string() < b.path.filename().string();
    });
    return rows;
}

// 按身份分组后切分：前 trainPerId 张进入训练子集，其余进入测试子集。
std::pair<std::vector<FeretImageRow>, std::vector<FeretImageRow>>
FeretDataset::split(const fs::path& dataDir, int trainPerId) const {
    std::map<std::string, std::vector<FeretImageRow>> grouped;
    for (const auto& row : list(dataDir)) {
        grouped[row.label].push_back(row);
    }

    std::vector<FeretImageRow> train;
    std::vector<FeretImageRow> test;
    for (auto& [label, rows] : grouped) {
        (void)label;
        std::sort(rows.begin(), rows.end(), [](const FeretImageRow& a, const FeretImageRow& b) {
            return a.index < b.index;
        });
        for (size_t i = 0; i < rows.size(); ++i) {
            if (static_cast<int>(i) < trainPerId) {
                train.push_back(rows[i]);
            } else {
                test.push_back(rows[i]);
            }
        }
    }
    return {train, test};
}

DatasetCatalogService::DatasetCatalogService(fs::path root) : root_(std::move(root)) {}

std::string DatasetCatalogService::relativePath(const fs::path& path) const {
    const fs::path lexical = path.lexically_relative(root_);
    const std::string lexicalText = lexical.generic_string();
    if (!lexicalText.empty() && lexicalText.rfind("..", 0) != 0) {
        return lexicalText;
    }
    try {
        return fs::relative(path, root_).generic_string();
    } catch (...) {
        return path.generic_string();
    }
}

std::string DatasetCatalogService::makeToken(const fs::path& relativePathValue) const {
    return relativePathValue.generic_string();
}

std::vector<FeretImageRow> DatasetCatalogService::rowsForSubset(const std::string& subset) const {
    const fs::path dataDir = root_ / "data" / "feret";
    if (subset == "gallery") {
        return dataset_.list(dataDir);
    }
    auto [trainRows, testRows] = dataset_.split(dataDir, 4);
    if (subset == "train") {
        return trainRows;
    }
    if (subset == "test") {
        return testRows;
    }
    throw std::runtime_error("invalid dataset subset: " + subset);
}


std::string DatasetCatalogService::thumbForPath(const std::filesystem::path& path) const {
    const std::string key = path.string();
    {
        std::lock_guard<std::mutex> lock(cacheMutex_);
        auto it = thumbCache_.find(key);
        if (it != thumbCache_.end()) {
            return it->second;
        }
    }
    cv::Mat gray = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        return "";
    }
    cv::resize(gray, gray, cv::Size(kImageWidth, kImageHeight), 0, 0, cv::INTER_AREA);
    const std::string thumb = imageToDataUrlLocal(gray);
    {
        std::lock_guard<std::mutex> lock(cacheMutex_);
        if (thumbCache_.size() > 4096) {
            thumbCache_.clear();
        }
        thumbCache_[key] = thumb;
    }
    return thumb;
}

DatasetPage DatasetCatalogService::page(const std::string& bank,
                                        const std::string& subset,
                                        const std::string& query,
                                        int pageValue,
                                        int pageSize) const {
    const std::string normalizedBank = bank == "train" ? "train" : "gallery";
    const std::string normalizedSubset = normalizedBank == "gallery" ? "gallery"
        : (subset == "test" ? "test" : "train");
    const int safePage = std::max(pageValue, 1);
    const int safePageSize = std::clamp(pageSize, 12, 72);
    auto rows = rowsForSubset(normalizedSubset);
    const std::string queryLower = query;
    rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const FeretImageRow& row) {
        if (queryLower.empty()) {
            return false;
        }
        const std::string name = row.path.filename().string();
        return row.label.find(queryLower) == std::string::npos && name.find(queryLower) == std::string::npos;
    }), rows.end());

    DatasetPage pageOut;
    pageOut.bank = normalizedBank;
    pageOut.subset = normalizedSubset;
    pageOut.query = query;
    pageOut.page = safePage;
    pageOut.pageSize = safePageSize;
    pageOut.total = static_cast<int>(rows.size());
    const int begin = std::min<int>((safePage - 1) * safePageSize, pageOut.total);
    const int end = std::min<int>(begin + safePageSize, pageOut.total);

    for (int i = begin; i < end; ++i) {
        const auto& row = rows[static_cast<size_t>(i)];
        const std::string thumb = thumbForPath(row.path);
        if (thumb.empty()) {
            continue;
        }
        DatasetItem item;
        item.id = std::to_string(i + 1);
        item.label = row.label;
        item.subset = normalizedSubset;
        item.relativePath = relativePath(row.path);
        item.pathToken = makeToken(item.relativePath);
        item.thumbUrl = thumb;
        pageOut.items.push_back(item);
    }
    return pageOut;
}

std::optional<FeretImageRow> DatasetCatalogService::resolveToken(const std::string& bank,
                                                                 const std::string& subset,
                                                                 const std::string& pathToken) const {
    const std::string normalizedBank = bank == "train" ? "train" : "gallery";
    const std::string normalizedSubset = normalizedBank == "gallery" ? "gallery"
        : (subset == "test" ? "test" : "train");
    for (const auto& row : rowsForSubset(normalizedSubset)) {
        if (makeToken(relativePath(row.path)) == pathToken) {
            return row;
        }
    }
    return std::nullopt;
}

ImagePreprocessor::ImagePreprocessor(int width, int height) : width_(width), height_(height) {}

// 推理/训练共享的灰度规范化：固定 80×80，可选 Gamma 与 CLAHE，保证模板与查询特征可比。
cv::Mat ImagePreprocessor::normalize(const cv::Mat& input, bool clahe, double gamma) const {
    cv::Mat gray;
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = input.clone();
    }
    cv::resize(gray, gray, cv::Size(width_, height_), 0, 0, cv::INTER_AREA);
    gray.convertTo(gray, CV_8U);

    if (std::abs(gamma - 1.0) > 1e-3) {
        gamma = std::max(gamma, 0.05);
        cv::Mat lut(1, 256, CV_8U);
        for (int i = 0; i < 256; ++i) {
            lut.at<unsigned char>(0, i) = cv::saturate_cast<unsigned char>(
                std::pow(static_cast<double>(i) / 255.0, gamma) * 255.0);
        }
        cv::LUT(gray, lut, gray);
    }

    if (clahe) {
        cv::Ptr<cv::CLAHE> op = cv::createCLAHE(2.0, cv::Size(8, 8));
        op->apply(gray, gray);
    }
    return gray;
}

cv::Mat ImagePreprocessor::rotate(const cv::Mat& gray, double angle) const {
    if (std::abs(angle) < 1e-6) {
        return gray.clone();
    }
    cv::Mat out;
    const cv::Point2f center(static_cast<float>(gray.cols) / 2.0f, static_cast<float>(gray.rows) / 2.0f);
    cv::Mat m = cv::getRotationMatrix2D(center, angle, 1.0);
    cv::warpAffine(gray, out, m, gray.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    return out;
}

cv::Mat ImagePreprocessor::perturb(const cv::Mat& gray, const std::string& kind, cv::RNG& rng) const {
    cv::Mat out;
    if (kind == "clean") {
        return gray.clone();
    }
    if (kind == "gaussian") {
        cv::Mat img;
        gray.convertTo(img, CV_32F);
        cv::Mat noise(gray.size(), CV_32F);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, 18.0);
        img += noise;
        img.convertTo(out, CV_8U);
        return out;
    }
    if (kind == "salt_pepper") {
        out = gray.clone();
        cv::Mat uniform(gray.size(), CV_32F);
        rng.fill(uniform, cv::RNG::UNIFORM, 0.0, 1.0);
        out.setTo(0, uniform < 0.025);
        out.setTo(255, uniform > 0.975);
        return out;
    }
    if (kind == "low_light") {
        return normalize(gray, false, 1.65);
    }
    if (kind == "occlusion") {
        out = gray.clone();
        const int oh = std::max(10, out.rows / 4);
        const int ow = std::max(18, out.cols / 2);
        const int x = (out.cols - ow) / 2;
        const int y = static_cast<int>(out.rows * 0.56);
        cv::rectangle(out, cv::Rect(x, y, ow, std::min(oh, out.rows - y)), cv::Scalar(20), cv::FILLED);
        return out;
    }
    if (kind == "rotation") {
        const int angles[] = {-12, -8, 8, 12};
        const int angle = angles[rng.uniform(0, 4)];
        return rotate(gray, static_cast<double>(angle));
    }
    if (kind == "rotation_m12") return rotate(gray, -12.0);
    if (kind == "rotation_m8") return rotate(gray, -8.0);
    if (kind == "rotation_p8") return rotate(gray, 8.0);
    if (kind == "rotation_p12") return rotate(gray, 12.0);
    throw std::runtime_error("unknown perturbation: " + kind);
}

QualityInfo ImagePreprocessor::assessQuality(const cv::Mat& gray, const DetectionInfo& detection) const {
    QualityInfo quality;
    cv::Mat source = gray.channels() == 1 ? gray : normalize(gray, false, 1.0);
    cv::Scalar meanValue = cv::mean(source);
    quality.brightness = meanValue[0];
    cv::Mat lap;
    cv::Laplacian(source, lap, CV_32F);
    cv::Scalar lapMean;
    cv::Scalar lapStddev;
    cv::meanStdDev(lap, lapMean, lapStddev);
    quality.sharpness = lapStddev[0] * lapStddev[0];
    quality.faceSize = detection.box.size() >= 4 ? std::min(detection.box[2], detection.box[3]) : std::min(source.cols, source.rows);
    quality.lowLight = quality.brightness < 52.0;
    quality.blurry = quality.sharpness < 40.0;
    quality.faceTooSmall = quality.faceSize < 42;
    quality.acceptable = !quality.faceTooSmall;
    std::vector<std::string> notes;
    if (quality.lowLight) notes.push_back("光照偏暗");
    if (quality.blurry) notes.push_back("图像偏模糊");
    if (quality.faceTooSmall) notes.push_back("人脸区域过小");
    if (!notes.empty()) {
        std::ostringstream out;
        for (size_t i = 0; i < notes.size(); ++i) {
            if (i) out << "，";
            out << notes[i];
        }
        quality.note = out.str();
    }
    return quality;
}

TraditionalRecognitionEngine::TraditionalRecognitionEngine()
    : preprocessor_(kImageWidth, kImageHeight) {}

std::string TraditionalRecognitionEngine::name() const { return "traditional"; }
std::string TraditionalRecognitionEngine::mode() const { return "baseline"; }
bool TraditionalRecognitionEngine::available() const { return true; }
std::string TraditionalRecognitionEngine::unavailableReason() const { return ""; }

void TraditionalRecognitionEngine::prepare(const fs::path& root) {
    root_ = root;
    cascadePath_ = root / "resources" / "haarcascade_frontalface_alt.xml";
}

cv::Mat TraditionalRecognitionEngine::preprocessGray(const cv::Mat& input, bool clahe, double gamma) const {
    return preprocessor_.normalize(input, clahe, gamma);
}

cv::Mat TraditionalRecognitionEngine::rotateGray(const cv::Mat& gray, double angle) const {
    return preprocessor_.rotate(gray, angle);
}

cv::Mat TraditionalRecognitionEngine::addNoise(const cv::Mat& gray, const std::string& kind, cv::RNG& rng) const {
    return preprocessor_.perturb(gray, kind, rng);
}

cv::Mat TraditionalRecognitionEngine::pcaInputRow(const cv::Mat& gray) const {
    cv::Mat f;
    gray.reshape(1, 1).convertTo(f, CV_32F, 1.0 / 255.0);
    return f;
}

cv::Mat TraditionalRecognitionEngine::lbpFeature(const cv::Mat& gray) const {
    cv::Mat img;
    gray.convertTo(img, CV_8U);
    const int h = img.rows - 2;
    const int w = img.cols - 2;
    cv::Mat mapped(h, w, CV_8U);
    const auto& table = lbpTable();

    for (int y = 1; y < img.rows - 1; ++y) {
        const unsigned char* prev = img.ptr<unsigned char>(y - 1);
        const unsigned char* curr = img.ptr<unsigned char>(y);
        const unsigned char* next = img.ptr<unsigned char>(y + 1);
        unsigned char* dst = mapped.ptr<unsigned char>(y - 1);
        for (int x = 1; x < img.cols - 1; ++x) {
            const unsigned char c = curr[x];
            int code = 0;
            code |= (prev[x - 1] >= c) << 0;
            code |= (prev[x] >= c) << 1;
            code |= (prev[x + 1] >= c) << 2;
            code |= (curr[x + 1] >= c) << 3;
            code |= (next[x + 1] >= c) << 4;
            code |= (next[x] >= c) << 5;
            code |= (next[x - 1] >= c) << 6;
            code |= (curr[x - 1] >= c) << 7;
            dst[x - 1] = table[code];
        }
    }

    cv::Mat feat(1, 4 * 4 * 59, CV_32F, cv::Scalar(0));
    int offset = 0;
    for (int gy = 0; gy < 4; ++gy) {
        const int y0 = gy * h / 4;
        const int y1 = (gy + 1) * h / 4;
        for (int gx = 0; gx < 4; ++gx) {
            const int x0 = gx * w / 4;
            const int x1 = (gx + 1) * w / 4;
            float hist[59] = {0.0f};
            for (int y = y0; y < y1; ++y) {
                const unsigned char* row = mapped.ptr<unsigned char>(y);
                for (int x = x0; x < x1; ++x) {
                    hist[row[x]] += 1.0f;
                }
            }
            const float denom = static_cast<float>((y1 - y0) * (x1 - x0)) + 1e-6f;
            for (float v : hist) {
                feat.at<float>(0, offset++) = v / denom;
            }
        }
    }
    return feat;
}

cv::Mat TraditionalRecognitionEngine::gaborFeature(const cv::Mat& gray) const {
    cv::Mat img;
    gray.convertTo(img, CV_32F, 1.0 / 255.0);
    cv::Mat feat(1, 4 * 4 * 4 * 2, CV_32F, cv::Scalar(0));
    int offset = 0;

    for (const auto& kernel : gaborKernels()) {
        cv::Mat response;
        cv::filter2D(img, response, CV_32F, kernel);
        response = cv::abs(response);
        for (int gy = 0; gy < 4; ++gy) {
            const int y0 = gy * response.rows / 4;
            const int y1 = (gy + 1) * response.rows / 4;
            for (int gx = 0; gx < 4; ++gx) {
                const int x0 = gx * response.cols / 4;
                const int x1 = (gx + 1) * response.cols / 4;
                cv::Mat cell = response(cv::Range(y0, y1), cv::Range(x0, x1));
                cv::Scalar mean;
                cv::Scalar stddev;
                cv::meanStdDev(cell, mean, stddev);
                feat.at<float>(0, offset++) = static_cast<float>(mean[0]);
                feat.at<float>(0, offset++) = static_cast<float>(stddev[0]);
            }
        }
    }
    return normalizeRow(feat);
}

// 三路特征入口：PCA 投影到训练子空间，LBP/Gabor 提取局部纹理与方向能量。
void TraditionalRecognitionEngine::extractFeatures(const cv::Mat& gray,
                                                   cv::Mat& pcaFeature,
                                                   cv::Mat& lbpFeatureOut,
                                                   cv::Mat& gaborFeatureOut) const {
    const cv::Mat x = pcaInputRow(gray);
    pcaFeature = (x - mean_) * pcaComponents_.t();
    pcaFeature = normalizeRow(pcaFeature);
    lbpFeatureOut = lbpFeature(gray);
    gaborFeatureOut = gaborFeature(gray);
}

std::pair<std::map<std::string, double>, double>
// 在训练模板上估计分支尺度与同/异身份距离分布，得到融合拒识阈值 unknownThreshold_。
TraditionalRecognitionEngine::calibrate(const cv::Mat& pca,
                                        const cv::Mat& lbp,
                                        const cv::Mat& gabor,
                                        const std::vector<std::string>& labels) const {
    const int n = static_cast<int>(labels.size());
    const int sample = std::min(n, 180);
    std::vector<int> indices;
    indices.reserve(sample);
    for (int i = 0; i < sample; ++i) {
        indices.push_back(sample == 1 ? 0 : static_cast<int>((static_cast<long long>(i) * (n - 1)) / (sample - 1)));
    }

    std::map<std::string, double> scales = {{"pca", 1.0}, {"lbp", 1.0}, {"gabor", 1.0}};
    for (const std::string name : {"pca", "lbp", "gabor"}) {
        const cv::Mat* mat = name == "pca" ? &pca : (name == "lbp" ? &lbp : &gabor);
        std::vector<double> nearest;
        for (int i : indices) {
            double best = std::numeric_limits<double>::infinity();
            for (int j = 0; j < n; ++j) {
                if (i == j) continue;
                const double d = name == "lbp" ? trimmedLbpChi2Distance(*mat, j, mat->row(i))
                                               : cosineDistance(*mat, j, mat->row(i));
                best = std::min(best, d);
            }
            nearest.push_back(best);
        }
        scales[name] = std::max(median(nearest), 1e-4);
    }

    std::vector<double> positive;
    std::vector<double> negative;
    for (int i : indices) {
        cv::Mat pi = pca.row(i);
        cv::Mat li = lbp.row(i);
        cv::Mat gi = gabor.row(i);
        double bestSame = std::numeric_limits<double>::infinity();
        double bestDiff = std::numeric_limits<double>::infinity();
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dp = cosineDistance(pca, j, pi) / std::max(scales["pca"], 1e-6);
            const double dl = trimmedLbpChi2Distance(lbp, j, li) / std::max(scales["lbp"], 1e-6);
            const double dg = cosineDistance(gabor, j, gi) / std::max(scales["gabor"], 1e-6);
            const double d = kWeightPca * dp + kWeightLbp * dl + kWeightGabor * dg;
            if (labels[j] == labels[i]) bestSame = std::min(bestSame, d);
            else bestDiff = std::min(bestDiff, d);
        }
        if (std::isfinite(bestSame)) positive.push_back(bestSame);
        if (std::isfinite(bestDiff)) negative.push_back(bestDiff);
    }

    double threshold = 1.0;
    if (!positive.empty() && !negative.empty()) {
        threshold = (quantile(positive, 0.95) + quantile(negative, 0.05)) / 2.0;
    } else if (!positive.empty()) {
        threshold = quantile(positive, 0.98) * 1.35;
    }
    threshold = std::max(threshold, 1e-3);
    return {scales, threshold};
}

std::vector<float> TraditionalRecognitionEngine::combinedDistances(const TemplateBank& bank,
                                                                   const cv::Mat& pca,
                                                                   const cv::Mat& lbp,
                                                                   const cv::Mat& gabor) const {
    std::vector<float> out(bank.pca.rows, 0.0f);
    const double sp = std::max(scales_.at("pca"), 1e-6);
    const double sl = std::max(scales_.at("lbp"), 1e-6);
    const double sg = std::max(scales_.at("gabor"), 1e-6);
    for (int i = 0; i < bank.pca.rows; ++i) {
        const double dp = cosineDistance(bank.pca, i, pca) / sp;
        const double dl = trimmedLbpChi2Distance(bank.lbp, i, lbp) / sl;
        const double dg = cosineDistance(bank.gabor, i, gabor) / sg;
        out[i] = static_cast<float>(kWeightPca * dp + kWeightLbp * dl + kWeightGabor * dg);
    }
    return out;
}

// 构建 TemplateBank：train 模式可 augment 多种扰动模板，gallery 模式仅登记 clean 模板。
void TraditionalRecognitionEngine::buildBank(const std::vector<FeretImageRow>& rows,
                                             bool augment,
                                             TemplateBank& bank,
                                             ProgressSink* progress,
                                             const std::string& stageLabel,
                                             int stageOffset,
                                             int stageTotal) {
    const std::vector<std::string> augmentations = augment
        ? std::vector<std::string>{"clean", "gaussian", "low_light", "occlusion",
                                   "rotation_m12", "rotation_m8", "rotation_p8", "rotation_p12"}
        : std::vector<std::string>{"clean"};
    const int templateCount = static_cast<int>(rows.size() * augmentations.size());
    bank.pca = cv::Mat(templateCount, pcaComponentsCount_, CV_32F);
    bank.lbp = cv::Mat(templateCount, 944, CV_32F);
    bank.gabor = cv::Mat(templateCount, 128, CV_32F);
    bank.embedding.release();
    bank.identityEmbedding.release();
    bank.labels.clear();
    bank.paths.clear();
    bank.subsets.clear();
    bank.identityLabels.clear();
    bank.labels.reserve(templateCount);
    bank.paths.reserve(templateCount);
    bank.subsets.reserve(templateCount);

    cv::RNG rng(20240527);
    int row = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        cv::Mat raw = cv::imread(rows[i].path.string(), cv::IMREAD_GRAYSCALE);
        if (raw.empty()) {
            throw std::runtime_error("failed to read image: " + rows[i].path.string());
        }
        const std::string rel = rows[i].path.generic_string();
        for (const auto& aug : augmentations) {
            cv::Mat disturbed = aug == "clean" ? raw : addNoise(raw, aug, rng);
            cv::Mat gray = preprocessGray(disturbed, true, 1.0);
            cv::Mat pf;
            cv::Mat lf;
            cv::Mat gf;
            extractFeatures(gray, pf, lf, gf);
            pf.copyTo(bank.pca.row(row));
            lf.copyTo(bank.lbp.row(row));
            gf.copyTo(bank.gabor.row(row));
            bank.labels.push_back(rows[i].label);
            bank.paths.push_back(aug == "clean" ? rel : rel + "#" + aug);
            bank.subsets.push_back(augment ? "train" : "gallery");
            ++row;
        }
        if (progress) {
            progress->update({stageLabel, stageOffset + static_cast<int>(i) + 1, stageTotal,
                              rows[i].path.filename().string()});
        }
    }
    normalizeRows(bank.pca);
    normalizeRows(bank.gabor);
}

void TraditionalRecognitionEngine::train(const std::vector<FeretImageRow>& trainRows,
                                         const std::vector<FeretImageRow>& galleryRows,
                                         TemplateBank& trainBank,
                                         TemplateBank& galleryBank,
                                         ProgressSink* progress) {
    std::vector<cv::Mat> normalizedTrain;
    cv::Mat x(static_cast<int>(trainRows.size()), kImageWidth * kImageHeight, CV_32F);
    for (size_t i = 0; i < trainRows.size(); ++i) {
        cv::Mat raw = cv::imread(trainRows[i].path.string(), cv::IMREAD_GRAYSCALE);
        if (raw.empty()) {
            throw std::runtime_error("failed to read image: " + trainRows[i].path.string());
        }
        cv::Mat gray = preprocessGray(raw, true, 1.0);
        normalizedTrain.push_back(gray);
        pcaInputRow(gray).copyTo(x.row(static_cast<int>(i)));
        if (progress) {
            progress->update({"扫描数据集", static_cast<int>(i) + 1, static_cast<int>(trainRows.size()),
                              trainRows[i].path.filename().string()});
        }
    }
    const int k = std::min<int>({120, x.rows - 1, x.cols});
    cv::PCA pca(x, cv::Mat(), cv::PCA::DATA_AS_ROW, k);
    mean_ = pca.mean.clone();
    pcaComponents_ = pca.eigenvectors.clone();
    pcaComponentsCount_ = k;

    buildBank(trainRows, true, trainBank, progress, "构建 train bank", 0, static_cast<int>(trainRows.size()));
    buildBank(galleryRows, false, galleryBank, progress, "构建 gallery bank", 0, static_cast<int>(galleryRows.size()));
    auto [scales, threshold] = calibrate(trainBank.pca, trainBank.lbp, trainBank.gabor, trainBank.labels);
    scales_ = scales;
    calibratedThreshold_ = threshold;
}

bool TraditionalRecognitionEngine::detectFaceGray(const cv::Mat& gray, cv::Mat& bgr, DetectionInfo& info) const {
    if (gray.channels() != 1) {
        return false;
    }
    cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
    info.inputShape = {gray.rows, gray.cols};
    cv::Rect box(0, 0, gray.cols, gray.rows);

    if (fs::exists(cascadePath_)) {
        {
            std::lock_guard<std::mutex> lock(cascadeMutex_);
            if (!cascadeLoaded_ && !cascadeLoadFailed_) {
                cascadeLoaded_ = cascade_.load(cascadePath_.string());
                cascadeLoadFailed_ = !cascadeLoaded_;
            }
            if (cascadeLoaded_) {
                std::vector<cv::Rect> faces;
                cascade_.detectMultiScale(gray, faces, 1.08, 4, 0, cv::Size(32, 32));
                if (!faces.empty()) {
                    box = *std::max_element(faces.begin(), faces.end(), [](const cv::Rect& a, const cv::Rect& b) {
                        return a.area() < b.area();
                    });
                    const int pad = static_cast<int>(0.18 * std::max(box.width, box.height));
                    const int x0 = std::max(0, box.x - pad);
                    const int y0 = std::max(0, box.y - pad);
                    const int x1 = std::min(gray.cols, box.x + box.width + pad);
                    const int y1 = std::min(gray.rows, box.y + box.height + pad);
                    box = cv::Rect(x0, y0, std::max(1, x1 - x0), std::max(1, y1 - y0));
                    info.method = "haar";
                    info.score = 1.0;
                }
            }
        }
    }

    if (info.method != "haar") {
        const int side = std::min(gray.rows, gray.cols);
        const int x0 = (gray.cols - side) / 2;
        const int y0 = (gray.rows - side) / 2;
        box = cv::Rect(x0, y0, side, side);
        info.method = "center";
    }

    info.box = {box.x, box.y, box.width, box.height};
    return true;
}

std::pair<cv::Mat, DetectionInfo> TraditionalRecognitionEngine::detectAndCropFace(const cv::Mat& input) const {
    cv::Mat bgr;
    cv::Mat gray;
    if (input.channels() == 1) {
        gray = input;
    } else {
        bgr = input;
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    }

    DetectionInfo info;
    if (!detectFaceGray(gray, bgr, info)) {
        throw std::runtime_error("invalid grayscale input");
    }

    const cv::Rect box(info.box[0], info.box[1], info.box[2], info.box[3]);
    cv::Mat crop = bgr(box).clone();
    cv::Mat cropGray;
    cv::cvtColor(crop, cropGray, cv::COLOR_BGR2GRAY);
    return {cropGray, info};
}

// 传统推理核心：多角度搜索后计算融合距离，再按策略聚合到身份级并应用阈值拒识。
Prediction TraditionalRecognitionEngine::recognizeGray(const cv::Mat& gray,
                                                       const RecognitionRequest& request,
                                                       const TemplateBank& bank,
                                                       double unknownThreshold,
                                                       bool includeThreshold,
                                                       bool align,
                                                       const std::string& strategy) const {
    const std::string activeStrategy = strategyDisplayName(
        strategy.empty() ? (request.bank == "train" ? trainStrategy_ : "legacy_min") : strategy);
    struct AlignmentRun {
        double angle = 0.0;
        int best = -1;
        float bestScore = std::numeric_limits<float>::infinity();
        std::vector<float> distances;
    };

    AlignmentRun bestRun;
    const std::vector<double> angles = align
        ? std::vector<double>(std::begin(kAlignmentAngles), std::end(kAlignmentAngles))
        : std::vector<double>{0.0};
    for (double angle : angles) {
        cv::Mat candidate = rotateGray(gray, angle);
        cv::Mat p;
        cv::Mat l;
        cv::Mat g;
        extractFeatures(candidate, p, l, g);
        AlignmentRun run;
        run.angle = angle;
        run.distances = combinedDistances(bank, p, l, g);
        for (int i = 0; i < static_cast<int>(run.distances.size()); ++i) {
            if (run.distances[static_cast<size_t>(i)] < run.bestScore) {
                run.bestScore = run.distances[static_cast<size_t>(i)];
                run.best = i;
            }
        }
        if (run.bestScore < bestRun.bestScore) {
            bestRun = std::move(run);
        }
    }

    std::vector<float> distances = std::move(bestRun.distances);
    std::vector<int> order(distances.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return distances[a] < distances[b];
    });
    if (order.empty()) {
        throw std::runtime_error("empty recognition bank");
    }

    struct IdentityScore {
        std::string label;
        double score = std::numeric_limits<double>::infinity();
        int bestIndex = -1;
    };

    std::vector<IdentityScore> identityOrder;
    if (activeStrategy == "identity_top3_mean" && request.bank == "train") {
        std::map<std::string, std::vector<std::pair<float, int>>> grouped;
        for (int idx : order) {
            grouped[bank.labels[idx]].push_back({distances[static_cast<size_t>(idx)], idx});
        }
        identityOrder.reserve(grouped.size());
        for (auto& [label, values] : grouped) {
            std::sort(values.begin(), values.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            const int kept = std::min<int>(3, values.size());
            double sum = 0.0;
            for (int i = 0; i < kept; ++i) {
                sum += values[static_cast<size_t>(i)].first;
            }
            identityOrder.push_back({label, sum / static_cast<double>(std::max(kept, 1)), values.front().second});
        }
        std::sort(identityOrder.begin(), identityOrder.end(), [](const IdentityScore& a, const IdentityScore& b) {
            return a.score < b.score;
        });
    } else {
        std::set<std::string> seen;
        for (int idx : order) {
            const std::string& label = bank.labels[idx];
            if (seen.count(label)) continue;
            identityOrder.push_back({label, distances[static_cast<size_t>(idx)], idx});
            seen.insert(label);
        }
    }

    if (identityOrder.empty()) {
        throw std::runtime_error("empty recognition identities");
    }

    const IdentityScore& bestIdentity = identityOrder.front();
    Prediction prediction;
    prediction.alignmentAngle = bestRun.angle;
    prediction.bank = request.bank;
    prediction.subset = request.subset;
    prediction.strategy = activeStrategy;
    prediction.engine = name();
    prediction.engineMode = mode();
    prediction.rawLabel = bestIdentity.label;
    prediction.known = bestIdentity.score <= unknownThreshold;
    prediction.label = prediction.known ? prediction.rawLabel
        : ((request.builtinSample && request.relaxBuiltinReject) ? prediction.rawLabel : "UNKNOWN");
    prediction.score = roundTo(bestIdentity.score, 5);
    prediction.threshold = includeThreshold ? roundTo(unknownThreshold, 5) : 0.0;
    prediction.confidence = roundTo(std::exp(-std::max<double>(bestIdentity.score, 0.0) / std::max(unknownThreshold, 1e-6)), 5);
    prediction.margin = identityOrder.size() > 1 ? roundTo(identityOrder[1].score - bestIdentity.score, 5) : 0.0;
    prediction.matchedPath = bestIdentity.bestIndex >= 0 ? bank.paths[static_cast<size_t>(bestIdentity.bestIndex)] : "";
    prediction.matchedSubset = bestIdentity.bestIndex >= 0 && bestIdentity.bestIndex < static_cast<int>(bank.subsets.size())
        ? bank.subsets[static_cast<size_t>(bestIdentity.bestIndex)] : subsetNameForBank(request.bank);

    for (const IdentityScore& item : identityOrder) {
        Candidate c;
        c.label = item.label;
        c.score = roundTo(item.score, 5);
        c.confidence = roundTo(std::exp(-std::max<double>(item.score, 0.0) / std::max(unknownThreshold, 1e-6)), 5);
        c.trainPath = item.bestIndex >= 0 ? bank.paths[static_cast<size_t>(item.bestIndex)] : "";
        prediction.top5.push_back(c);
        if (prediction.top5.size() >= 5) break;
    }
    return prediction;
}

Prediction TraditionalRecognitionEngine::recognize(const cv::Mat& bgr,
                                                   const RecognitionRequest& request,
                                                   const TemplateBank& trainBank,
                                                   const TemplateBank& galleryBank,
                                                   double unknownThreshold,
                                                   bool includeThreshold,
                                                   ProgressSink* progress) {
    (void)progress;
    const TemplateBank& bank = request.bank == "train" ? trainBank : galleryBank;
    auto [crop, detection] = detectAndCropFace(bgr);
    cv::Mat pre = preprocessGray(crop, true, 1.0);
    Prediction prediction = recognizeGray(pre, request, bank, unknownThreshold, includeThreshold, true);
    prediction.detection = detection;
    prediction.quality = preprocessor_.assessQuality(pre, detection);
    prediction.facePreview = imageToDataUrlLocal(pre);
    prediction.builtinSample = request.builtinSample;
    return prediction;
}

std::string TraditionalRecognitionEngine::selectTrainStrategy(const std::vector<ImageRow>& testRows,
                                                              const TemplateBank& trainBank,
                                                              double unknownThreshold,
                                                              int limitArg) {
    const int limit = limitArg > 0 ? std::min<int>(limitArg, testRows.size())
                                   : static_cast<int>(testRows.size());
    int legacyCorrect = 0;
    int aggregateCorrect = 0;
    for (int i = 0; i < limit; ++i) {
        const auto& item = testRows[static_cast<size_t>(i)];
        cv::Mat raw = cv::imread(item.path.string(), cv::IMREAD_GRAYSCALE);
        if (raw.empty()) {
            throw std::runtime_error("failed to read image: " + item.path.string());
        }
        cv::Mat gray = preprocessGray(raw, true, 1.0);
        RecognitionRequest req;
        req.bank = "train";
        req.subset = "test";
        Prediction legacy = recognizeGray(gray, req, trainBank, unknownThreshold, false, false, "legacy_min");
        Prediction aggregate = recognizeGray(gray, req, trainBank, unknownThreshold, false, false, "identity_top3_mean");
        if (legacy.rawLabel == item.label) ++legacyCorrect;
        if (aggregate.rawLabel == item.label) ++aggregateCorrect;
    }

    const double legacyAccuracy = limit ? static_cast<double>(legacyCorrect) / static_cast<double>(limit) : 0.0;
    const double aggregateAccuracy = limit ? static_cast<double>(aggregateCorrect) / static_cast<double>(limit) : 0.0;
    const std::string selected = aggregateCorrect > legacyCorrect ? "identity_top3_mean" : "legacy_min";
    strategySelectionTotal_ = limit;
    strategyLegacyCorrect_ = legacyCorrect;
    strategyAggregateCorrect_ = aggregateCorrect;
    trainStrategy_ = selected;

    std::ostringstream out;
    out << "{"
        << q("method") << ":" << q("clean_holdout") << ","
        << q("total") << ":" << limit << ","
        << q("selected") << ":" << q(selected) << ","
        << q("legacy_min") << ":{"
        << q("correct") << ":" << legacyCorrect << ","
        << q("accuracy") << ":" << number(roundTo(legacyAccuracy, 5), 5) << "},"
        << q("identity_top3_mean") << ":{"
        << q("correct") << ":" << aggregateCorrect << ","
        << q("accuracy") << ":" << number(roundTo(aggregateAccuracy, 5), 5) << "}"
        << "}";
    strategySelectionJson_ = out.str();
    return selected;
}

void TraditionalRecognitionEngine::loadState(const cv::Mat& mean,
                                             const cv::Mat& pcaComponents,
                                             int pcaComponentsCount,
                                             const std::map<std::string, double>& scales,
                                             const std::string& trainStrategy,
                                             const std::string& strategySelectionJson,
                                             int strategySelectionTotal,
                                             int strategyLegacyCorrect,
                                             int strategyAggregateCorrect) {
    mean_ = mean.clone();
    pcaComponents_ = pcaComponents.clone();
    pcaComponentsCount_ = pcaComponentsCount;
    scales_ = scales;
    trainStrategy_ = trainStrategy.empty() ? "legacy_min" : trainStrategy;
    strategySelectionJson_ = strategySelectionJson.empty() ? "{}" : strategySelectionJson;
    strategySelectionTotal_ = strategySelectionTotal;
    strategyLegacyCorrect_ = strategyLegacyCorrect;
    strategyAggregateCorrect_ = strategyAggregateCorrect;
}

SFaceRecognitionEngine::SFaceRecognitionEngine() : preprocessor_(kSFaceWidth, kSFaceHeight) {}

std::string SFaceRecognitionEngine::name() const { return "sface"; }
std::string SFaceRecognitionEngine::mode() const { return "enhanced"; }
bool SFaceRecognitionEngine::available() const { return available_; }
std::string SFaceRecognitionEngine::unavailableReason() const { return reason_; }

void SFaceRecognitionEngine::prepare(const fs::path& root) {
    root_ = root;
    const fs::path modelDir = root / "resources" / "models";
    detectorPath_ = findModelByPrefix(modelDir, "face_detection_yunet");
    recognizerPath_ = findModelByPrefix(modelDir, "face_recognition_sface");
    if (detectorPath_.empty() || recognizerPath_.empty()) {
        available_ = false;
        reason_ = "YuNet/SFace ONNX 模型缺失";
        detector_.release();
        recognizer_.release();
        return;
    }
    try {
        detector_ = cv::FaceDetectorYN::create(detectorPath_.string(), "", cv::Size(320, 320), 0.8f, 0.3f, 5000);
        recognizer_ = cv::FaceRecognizerSF::create(recognizerPath_.string(), "");
        available_ = true;
        reason_.clear();
    } catch (const std::exception& ex) {
        available_ = false;
        reason_ = ex.what();
        detector_.release();
        recognizer_.release();
    }
}

SFaceRecognitionEngine::FaceCrop SFaceRecognitionEngine::detectAndAlign(const cv::Mat& bgr) const {
    if (!available_ || detector_.empty() || recognizer_.empty()) {
        throw std::runtime_error("SFace engine unavailable: " + reason_);
    }
    cv::Mat color = bgr.channels() == 3 ? bgr : cv::Mat();
    if (color.empty()) {
        cv::cvtColor(bgr, color, cv::COLOR_GRAY2BGR);
    }
    const int minSide = std::min(color.cols, color.rows);
    double scale = 1.0;
    if (minSide < 160) {
        scale = 320.0 / static_cast<double>(std::max(1, minSide));
    }
    cv::Mat resized;
    if (std::abs(scale - 1.0) > 1e-6) {
        cv::resize(color, resized, cv::Size(), scale, scale, cv::INTER_CUBIC);
    } else {
        resized = color;
    }

    detector_->setInputSize(resized.size());
    cv::Mat faces;
    detector_->detect(resized, faces);

    DetectionInfo info;
    info.inputShape = {color.rows, color.cols};
    cv::Mat aligned;
    cv::Mat faceMat;
    if (!faces.empty() && faces.rows > 0) {
        int bestRow = 0;
        float bestScore = faces.at<float>(0, 14);
        for (int i = 1; i < faces.rows; ++i) {
            const float score = faces.at<float>(i, 14);
            if (score > bestScore) {
                bestScore = score;
                bestRow = i;
            }
        }
        faceMat = faces.row(bestRow).clone();
        if (std::abs(scale - 1.0) > 1e-6) {
            for (int c = 0; c < 14; ++c) {
                faceMat.at<float>(0, c) /= static_cast<float>(scale);
            }
        }
        info.method = "yunet";
        info.score = faceMat.at<float>(0, 14);
        info.box = {
            static_cast<int>(faceMat.at<float>(0, 0)),
            static_cast<int>(faceMat.at<float>(0, 1)),
            static_cast<int>(faceMat.at<float>(0, 2)),
            static_cast<int>(faceMat.at<float>(0, 3))
        };
        recognizer_->alignCrop(color, faceMat, aligned);
    } else {
        const int side = std::min(color.cols, color.rows);
        const int x0 = (color.cols - side) / 2;
        const int y0 = (color.rows - side) / 2;
        cv::Rect box(x0, y0, side, side);
        cv::Mat fallback = color(box).clone();
        cv::resize(fallback, aligned, cv::Size(kSFaceWidth, kSFaceHeight), 0, 0, cv::INTER_CUBIC);
        info.method = "center_fallback";
        info.box = {box.x, box.y, box.width, box.height};
    }
    cv::Mat alignedGray;
    cv::cvtColor(aligned, alignedGray, cv::COLOR_BGR2GRAY);
    QualityInfo quality = preprocessor_.assessQuality(alignedGray, info);
    if (info.method == "center_fallback") {
        quality.acceptable = false;
        quality.note = quality.note.empty() ? "未检测到稳定关键点，已使用中心裁剪回退" : quality.note + "；未检测到稳定关键点，已使用中心裁剪回退";
    }
    return {aligned, info, quality, alignedGray};
}

cv::Mat SFaceRecognitionEngine::embeddingForAligned(const cv::Mat& aligned) const {
    cv::Mat feature;
    recognizer_->feature(aligned, feature);
    feature.convertTo(feature, CV_32F);
    feature /= static_cast<float>(cv::norm(feature) + 1e-6);
    return feature;
}

void SFaceRecognitionEngine::buildIdentityCentroids(TemplateBank& bank) const {
    std::map<std::string, std::vector<cv::Mat>> grouped;
    for (int i = 0; i < bank.embedding.rows; ++i) {
        grouped[bank.labels[static_cast<size_t>(i)]].push_back(bank.embedding.row(i).clone());
    }
    bank.identityLabels.clear();
    bank.identityEmbedding = cv::Mat(static_cast<int>(grouped.size()), bank.embedding.cols, CV_32F);
    int row = 0;
    for (const auto& [label, features] : grouped) {
        cv::Mat sum = cv::Mat::zeros(1, bank.embedding.cols, CV_32F);
        for (const auto& feat : features) {
            sum += feat;
        }
        sum /= static_cast<float>(std::max<int>(features.size(), 1));
        sum /= static_cast<float>(cv::norm(sum) + 1e-6);
        sum.copyTo(bank.identityEmbedding.row(row));
        bank.identityLabels.push_back(label);
        ++row;
    }
}

void SFaceRecognitionEngine::buildBank(const std::vector<FeretImageRow>& rows,
                                       const std::string& subset,
                                       TemplateBank& bank,
                                       ProgressSink* progress,
                                       const std::string& stageLabel,
                                       int stageOffset,
                                       int stageTotal) const {
    bank.embedding = cv::Mat(static_cast<int>(rows.size()), 128, CV_32F);
    bank.pca.release();
    bank.lbp.release();
    bank.gabor.release();
    bank.identityEmbedding.release();
    bank.labels.clear();
    bank.paths.clear();
    bank.subsets.clear();
    bank.identityLabels.clear();
    bank.labels.reserve(rows.size());
    bank.paths.reserve(rows.size());
    bank.subsets.reserve(rows.size());

    int row = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        cv::Mat bgr = cv::imread(rows[i].path.string(), cv::IMREAD_COLOR);
        if (bgr.empty()) {
            throw std::runtime_error("failed to read image: " + rows[i].path.string());
        }
        FaceCrop crop = detectAndAlign(bgr);
        cv::Mat feat = embeddingForAligned(crop.aligned);
        feat.copyTo(bank.embedding.row(row));
        bank.labels.push_back(rows[i].label);
        bank.paths.push_back(rows[i].path.generic_string());
        bank.subsets.push_back(subset);
        ++row;
        if (progress) {
            progress->update({stageLabel, stageOffset + static_cast<int>(i) + 1, stageTotal,
                              rows[i].path.filename().string()});
        }
    }
    buildIdentityCentroids(bank);

    std::vector<double> sameDistances;
    std::vector<double> diffDistances;
    for (int i = 0; i < bank.embedding.rows; ++i) {
        double bestSame = std::numeric_limits<double>::infinity();
        double bestDiff = std::numeric_limits<double>::infinity();
        for (int j = 0; j < bank.embedding.rows; ++j) {
            if (i == j) continue;
            const double d = cosineDistance(bank.embedding, j, bank.embedding.row(i));
            if (bank.labels[static_cast<size_t>(i)] == bank.labels[static_cast<size_t>(j)]) bestSame = std::min(bestSame, d);
            else bestDiff = std::min(bestDiff, d);
        }
        if (std::isfinite(bestSame)) sameDistances.push_back(bestSame);
        if (std::isfinite(bestDiff)) diffDistances.push_back(bestDiff);
    }
    if (!sameDistances.empty() && !diffDistances.empty()) {
        calibratedThreshold_ = std::max(0.08, (quantile(sameDistances, 0.95) + quantile(diffDistances, 0.05)) / 2.0);
    } else {
        calibratedThreshold_ = 0.35;
    }
}

void SFaceRecognitionEngine::train(const std::vector<FeretImageRow>& trainRows,
                                   const std::vector<FeretImageRow>& galleryRows,
                                   TemplateBank& trainBank,
                                   TemplateBank& galleryBank,
                                   ProgressSink* progress) {
    if (!available_) {
        trainBank = {};
        galleryBank = {};
        return;
    }
    buildBank(trainRows, "train", trainBank, progress, "构建 SFace train bank", 0, static_cast<int>(trainRows.size()));
    buildBank(galleryRows, "gallery", galleryBank, progress, "构建 SFace gallery bank", 0, static_cast<int>(galleryRows.size()));
}

Prediction SFaceRecognitionEngine::recognizeEmbedding(const FaceCrop& crop,
                                                      const RecognitionRequest& request,
                                                      const TemplateBank& bank,
                                                      double unknownThreshold,
                                                      bool includeThreshold) const {
    cv::Mat feat = embeddingForAligned(crop.aligned);
    struct IdentityScore {
        std::string label;
        double score = std::numeric_limits<double>::infinity();
        int bestIndex = -1;
    };
    std::map<std::string, std::vector<std::pair<double, int>>> grouped;
    for (int i = 0; i < bank.embedding.rows; ++i) {
        const double d = cosineDistance(bank.embedding, i, feat);
        grouped[bank.labels[static_cast<size_t>(i)]].push_back({d, i});
    }

    std::vector<IdentityScore> scores;
    scores.reserve(grouped.size());
    for (const auto& [label, valuesInput] : grouped) {
        auto values = valuesInput;
        std::sort(values.begin(), values.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const double bestTemplate = values.front().first;
        const int bestIndex = values.front().second;

        double centroidDistance = bestTemplate;
        auto it = std::find(bank.identityLabels.begin(), bank.identityLabels.end(), label);
        if (it != bank.identityLabels.end() && !bank.identityEmbedding.empty()) {
            const int centroidRow = static_cast<int>(std::distance(bank.identityLabels.begin(), it));
            centroidDistance = cosineDistance(bank.identityEmbedding, centroidRow, feat);
        }
        const double aggregate = 0.7 * bestTemplate + 0.3 * centroidDistance;
        scores.push_back({label, aggregate, bestIndex});
    }
    std::sort(scores.begin(), scores.end(), [](const IdentityScore& a, const IdentityScore& b) {
        return a.score < b.score;
    });
    if (scores.empty()) {
        throw std::runtime_error("empty SFace bank");
    }

    const IdentityScore& best = scores.front();
    Prediction prediction;
    prediction.bank = request.bank;
    prediction.subset = request.subset;
    prediction.strategy = "identity_template_centroid";
    prediction.engine = name();
    prediction.engineMode = mode();
    prediction.rawLabel = best.label;
    prediction.known = best.score <= unknownThreshold;
    prediction.label = prediction.known ? prediction.rawLabel
        : ((request.builtinSample && request.relaxBuiltinReject) ? prediction.rawLabel : "UNKNOWN");
    prediction.score = roundTo(best.score, 5);
    prediction.threshold = includeThreshold ? roundTo(unknownThreshold, 5) : 0.0;
    prediction.confidence = roundTo(std::exp(-std::max<double>(best.score, 0.0) / std::max(unknownThreshold, 1e-6)), 5);
    prediction.margin = scores.size() > 1 ? roundTo(scores[1].score - best.score, 5) : 0.0;
    prediction.matchedPath = best.bestIndex >= 0 ? bank.paths[static_cast<size_t>(best.bestIndex)] : "";
    prediction.matchedSubset = best.bestIndex >= 0 && best.bestIndex < static_cast<int>(bank.subsets.size())
        ? bank.subsets[static_cast<size_t>(best.bestIndex)] : subsetNameForBank(request.bank);
    for (const auto& item : scores) {
        Candidate c;
        c.label = item.label;
        c.score = roundTo(item.score, 5);
        c.confidence = roundTo(std::exp(-std::max<double>(item.score, 0.0) / std::max(unknownThreshold, 1e-6)), 5);
        c.trainPath = item.bestIndex >= 0 ? bank.paths[static_cast<size_t>(item.bestIndex)] : "";
        prediction.top5.push_back(c);
        if (prediction.top5.size() >= 5) break;
    }
    return prediction;
}

Prediction SFaceRecognitionEngine::recognize(const cv::Mat& bgr,
                                             const RecognitionRequest& request,
                                             const TemplateBank& trainBank,
                                             const TemplateBank& galleryBank,
                                             double unknownThreshold,
                                             bool includeThreshold,
                                             ProgressSink* progress) {
    (void)progress;
    const TemplateBank& bank = request.bank == "train" ? trainBank : galleryBank;
    FaceCrop crop = detectAndAlign(bgr);
    Prediction prediction = recognizeEmbedding(crop, request, bank, unknownThreshold, includeThreshold);
    prediction.detection = crop.detection;
    prediction.quality = crop.quality;
    prediction.facePreview = imageToDataUrlLocal(crop.face);
    prediction.builtinSample = request.builtinSample;
    return prediction;
}

std::unique_ptr<RecognitionEngine> RecognitionEngineFactory::create(const std::string& requestedName) {
    if (requestedName == "sface") {
        return std::make_unique<SFaceRecognitionEngine>();
    }
    return std::make_unique<TraditionalRecognitionEngine>();
}

TrainingService::TrainingService(fs::path root) : root_(std::move(root)) {}

TrainingService::Result TrainingService::train(const TrainOptions& options,
                                               TraditionalRecognitionEngine& traditionalEngine,
                                               SFaceRecognitionEngine& enhancedEngine,
                                               ProgressSink* progress) {
    const fs::path dataDir = options.dataDir.empty() ? root_ / "data" / "feret" : options.dataDir;
    const auto [trainRows, testRows] = FeretDataset().split(dataDir, options.trainPerId);
    const auto galleryRows = FeretDataset().list(dataDir);
    if (trainRows.empty() || testRows.empty()) {
        throw std::runtime_error("FERET train/test split is empty");
    }

    Result result;
    traditionalEngine.prepare(root_);
    traditionalEngine.train(trainRows, galleryRows, result.traditionalTrain, result.traditionalGallery, progress);
    result.traditionalThreshold = traditionalEngine.calibratedThreshold();
    result.traditionalCleanAccuracy = 0.0;
    {
        int correct = 0;
        for (const auto& item : testRows) {
            cv::Mat gray = cv::imread(item.path.string(), cv::IMREAD_GRAYSCALE);
            if (gray.empty()) continue;
            RecognitionRequest req;
            req.bank = "train";
            req.subset = "test";
            Prediction pred = traditionalEngine.recognizeGrayPublic(
                traditionalEngine.preprocessGrayPublic(gray, true, 1.0), req, result.traditionalTrain,
                result.traditionalThreshold, false, false, "legacy_min");
            if (pred.rawLabel == item.label) ++correct;
        }
        result.traditionalCleanAccuracy = static_cast<double>(correct) / static_cast<double>(std::max<size_t>(1, testRows.size()));
    }
    traditionalEngine.selectTrainStrategyPublic(testRows, result.traditionalTrain, result.traditionalThreshold);

    if (enhancedEngine.available()) {
        enhancedEngine.prepare(root_);
        enhancedEngine.train(trainRows, galleryRows, result.enhancedTrain, result.enhancedGallery, progress);
        result.enhancedThreshold = enhancedEngine.calibratedThreshold();
        int correct = 0;
        for (const auto& item : testRows) {
            cv::Mat bgr = cv::imread(item.path.string(), cv::IMREAD_COLOR);
            if (bgr.empty()) continue;
            RecognitionRequest req;
            req.bank = "train";
            req.subset = "test";
            Prediction pred = enhancedEngine.recognize(bgr, req, result.enhancedTrain, result.enhancedGallery,
                                                       result.enhancedThreshold, false, nullptr);
            if (pred.rawLabel == item.label) ++correct;
        }
        result.enhancedCleanAccuracy = static_cast<double>(correct) / static_cast<double>(std::max<size_t>(1, testRows.size()));
    }

    if (enhancedEngine.available() && result.enhancedCleanAccuracy > result.traditionalCleanAccuracy) {
        result.selectedEngine = "sface";
        result.selectedEngineMode = "enhanced";
        result.selectionReason = "SFace clean 指标准确率高于传统基线";
    } else {
        result.selectedEngine = "traditional";
        result.selectedEngineMode = "baseline";
        result.selectionReason = enhancedEngine.available()
            ? "传统 clean 指标更高，保留传统引擎为默认指标"
            : enhancedEngine.unavailableReason();
    }
    return result;
}

EvaluationService::EvaluationService(fs::path root) : root_(std::move(root)) {}

EvaluationResult EvaluationService::evaluateTraditional(const EvaluationOptions& options,
                                                        TraditionalRecognitionEngine& engine,
                                                        const TemplateBank& trainBank,
                                                        double unknownThreshold,
                                                        ProgressSink* progress) const {
    const fs::path dataDir = options.dataDir.empty() ? root_ / "data" / "feret" : options.dataDir;
    auto [trainRows, testRows] = FeretDataset().split(dataDir, 4);
    (void)trainRows;
    const std::vector<std::string> conditions = options.conditions.empty()
        ? std::vector<std::string>{"clean", "gaussian", "low_light", "occlusion", "rotation"}
        : options.conditions;

    EvaluationResult result;
    result.engine = "traditional";
    cv::RNG rng(20240527);
    ImagePreprocessor preprocessor(kImageWidth, kImageHeight);

    for (size_t c = 0; c < conditions.size(); ++c) {
        const auto start = std::chrono::steady_clock::now();
        EvaluationRow row;
        row.condition = conditions[c];
        row.bank = "train";
        row.strategy = engine.trainStrategy();
        row.engine = "traditional";
        std::vector<double> confidences;
        std::vector<double> margins;
        const int limit = options.limitPerCondition > 0 ? std::min<int>(options.limitPerCondition, testRows.size())
                                                        : static_cast<int>(testRows.size());
        for (int i = 0; i < limit; ++i) {
            const auto& item = testRows[static_cast<size_t>(i)];
            cv::Mat raw = cv::imread(item.path.string(), cv::IMREAD_GRAYSCALE);
            if (raw.empty()) {
                throw std::runtime_error("failed to read image: " + item.path.string());
            }
            cv::Mat disturbed = row.condition == "clean" ? raw : preprocessor.perturb(raw, row.condition, rng);
            cv::Mat bgr;
            cv::cvtColor(disturbed, bgr, cv::COLOR_GRAY2BGR);
            RecognitionRequest req;
            req.bank = "train";
            req.subset = "test";
            Prediction pred = engine.recognize(bgr, req, trainBank, trainBank, unknownThreshold, false, nullptr);
            ++row.total;
            if (pred.rawLabel == item.label) ++row.correct;
            if (pred.rawLabel == item.label) ++row.legacyCorrect;
            confidences.push_back(pred.confidence);
            margins.push_back(pred.margin);
            if (progress) {
                progress->update({"evaluate(train) " + row.condition, i + 1, limit, item.path.filename().string()});
            }
        }
        row.accuracy = row.total ? static_cast<double>(row.correct) / static_cast<double>(row.total) : 0.0;
        row.legacyAccuracy = row.total ? static_cast<double>(row.legacyCorrect) / static_cast<double>(row.total) : 0.0;
        row.avgConfidence = confidences.empty() ? 0.0 : std::accumulate(confidences.begin(), confidences.end(), 0.0) / confidences.size();
        row.avgMargin = margins.empty() ? 0.0 : std::accumulate(margins.begin(), margins.end(), 0.0) / margins.size();
        row.durationSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        result.rows.push_back(row);
    }
    return result;
}

EvaluationResult EvaluationService::evaluateGalleryTraditional(const fs::path& dataDirArg,
                                                               TraditionalRecognitionEngine& engine,
                                                               const TemplateBank& galleryBank,
                                                               ProgressSink* progress) const {
    const fs::path dataDir = dataDirArg.empty() ? root_ / "data" / "feret" : dataDirArg;
    const auto rows = FeretDataset().list(dataDir);

    EvaluationResult result;
    result.engine = "traditional";
    EvaluationRow row;
    row.condition = "gallery_closed_set";
    row.bank = "gallery";
    row.strategy = "legacy_min";
    row.engine = "traditional";
    const auto start = std::chrono::steady_clock::now();

    std::vector<double> confidences;
    std::vector<double> margins;
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
        const auto& item = rows[static_cast<size_t>(i)];
        cv::Mat bgr = cv::imread(item.path.string(), cv::IMREAD_COLOR);
        if (bgr.empty()) throw std::runtime_error("failed to read image: " + item.path.string());
        RecognitionRequest req;
        req.bank = "gallery";
        req.subset = "gallery";
        req.builtinSample = true;
        req.relaxBuiltinReject = true;
        Prediction pred = engine.recognize(bgr, req, galleryBank, galleryBank, 1e9, false, nullptr);
        ++row.total;
        if (pred.rawLabel == item.label) {
            ++row.correct;
            ++row.legacyCorrect;
        }
        confidences.push_back(pred.confidence);
        margins.push_back(pred.margin);
        if (progress) {
            progress->update({"evaluate(gallery)", i + 1, static_cast<int>(rows.size()), item.path.filename().string()});
        }
    }
    row.accuracy = row.total ? static_cast<double>(row.correct) / static_cast<double>(row.total) : 0.0;
    row.legacyAccuracy = row.accuracy;
    row.avgConfidence = confidences.empty() ? 0.0 : std::accumulate(confidences.begin(), confidences.end(), 0.0) / confidences.size();
    row.avgMargin = margins.empty() ? 0.0 : std::accumulate(margins.begin(), margins.end(), 0.0) / margins.size();
    row.durationSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.rows.push_back(row);
    return result;
}

EvaluationResult EvaluationService::evaluateSFace(const EvaluationOptions& options,
                                                  SFaceRecognitionEngine& engine,
                                                  const TemplateBank& trainBank,
                                                  double unknownThreshold,
                                                  ProgressSink* progress) const {
    const fs::path dataDir = options.dataDir.empty() ? root_ / "data" / "feret" : options.dataDir;
    auto [trainRows, testRows] = FeretDataset().split(dataDir, 4);
    (void)trainRows;
    const std::vector<std::string> conditions = options.conditions.empty()
        ? std::vector<std::string>{"clean", "gaussian", "low_light", "occlusion", "rotation"}
        : options.conditions;

    EvaluationResult result;
    result.engine = "sface";
    cv::RNG rng(20240527);
    ImagePreprocessor preprocessor(kImageWidth, kImageHeight);

    for (const auto& condition : conditions) {
        const auto start = std::chrono::steady_clock::now();
        EvaluationRow row;
        row.condition = condition;
        row.bank = "train";
        row.strategy = "identity_template_centroid";
        row.engine = "sface";
        std::vector<double> confidences;
        std::vector<double> margins;
        const int limit = options.limitPerCondition > 0 ? std::min<int>(options.limitPerCondition, testRows.size())
                                                        : static_cast<int>(testRows.size());
        for (int i = 0; i < limit; ++i) {
            const auto& item = testRows[static_cast<size_t>(i)];
            cv::Mat raw = cv::imread(item.path.string(), cv::IMREAD_GRAYSCALE);
            if (raw.empty()) throw std::runtime_error("failed to read image: " + item.path.string());
            cv::Mat disturbed = condition == "clean" ? raw : preprocessor.perturb(raw, condition, rng);
            cv::Mat bgr;
            cv::cvtColor(disturbed, bgr, cv::COLOR_GRAY2BGR);
            RecognitionRequest req;
            req.bank = "train";
            req.subset = "test";
            Prediction pred = engine.recognize(bgr, req, trainBank, trainBank, unknownThreshold, false, nullptr);
            ++row.total;
            if (pred.rawLabel == item.label) ++row.correct;
            confidences.push_back(pred.confidence);
            margins.push_back(pred.margin);
            if (progress) {
                progress->update({"evaluate(train) " + condition, i + 1, limit, item.path.filename().string()});
            }
        }
        row.accuracy = row.total ? static_cast<double>(row.correct) / static_cast<double>(row.total) : 0.0;
        row.legacyAccuracy = row.accuracy;
        row.avgConfidence = confidences.empty() ? 0.0 : std::accumulate(confidences.begin(), confidences.end(), 0.0) / confidences.size();
        row.avgMargin = margins.empty() ? 0.0 : std::accumulate(margins.begin(), margins.end(), 0.0) / margins.size();
        row.durationSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        result.rows.push_back(row);
    }
    return result;
}

EvaluationResult EvaluationService::evaluateGallerySFace(const fs::path& dataDirArg,
                                                         SFaceRecognitionEngine& engine,
                                                         const TemplateBank& galleryBank,
                                                         ProgressSink* progress) const {
    const fs::path dataDir = dataDirArg.empty() ? root_ / "data" / "feret" : dataDirArg;
    const auto rows = FeretDataset().list(dataDir);
    EvaluationResult result;
    result.engine = "sface";
    EvaluationRow row;
    row.condition = "gallery_closed_set";
    row.bank = "gallery";
    row.strategy = "identity_template_centroid";
    row.engine = "sface";
    const auto start = std::chrono::steady_clock::now();
    std::vector<double> confidences;
    std::vector<double> margins;
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
        const auto& item = rows[static_cast<size_t>(i)];
        cv::Mat bgr = cv::imread(item.path.string(), cv::IMREAD_COLOR);
        if (bgr.empty()) throw std::runtime_error("failed to read image: " + item.path.string());
        RecognitionRequest req;
        req.bank = "gallery";
        req.subset = "gallery";
        req.builtinSample = true;
        req.relaxBuiltinReject = true;
        Prediction pred = engine.recognize(bgr, req, galleryBank, galleryBank, 1e9, false, nullptr);
        ++row.total;
        if (pred.rawLabel == item.label) {
            ++row.correct;
            ++row.legacyCorrect;
        }
        confidences.push_back(pred.confidence);
        margins.push_back(pred.margin);
        if (progress) {
            progress->update({"evaluate(gallery)", i + 1, static_cast<int>(rows.size()), item.path.filename().string()});
        }
    }
    row.accuracy = row.total ? static_cast<double>(row.correct) / static_cast<double>(row.total) : 0.0;
    row.legacyAccuracy = row.accuracy;
    row.avgConfidence = confidences.empty() ? 0.0 : std::accumulate(confidences.begin(), confidences.end(), 0.0) / confidences.size();
    row.avgMargin = margins.empty() ? 0.0 : std::accumulate(margins.begin(), margins.end(), 0.0) / margins.size();
    row.durationSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.rows.push_back(row);
    return result;
}

JobService::JobProgressSink::JobProgressSink(JobService& service, std::string jobId)
    : service_(service), jobId_(std::move(jobId)) {}

void JobService::JobProgressSink::update(const ProgressSnapshot& snapshot) {
    service_.updateProgress(jobId_, snapshot);
}

JobService::JobService(FaceGuardModel& model) : model_(model), worker_(&JobService::workerLoop, this) {}

JobService::~JobService() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::string JobService::enqueue(Type type) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto busyStatus = [](const std::string& status) {
        return status == "queued" || status == "running";
    };
    for (const auto& [id, record] : jobs_) {
        (void)id;
        if (record.type == type && busyStatus(record.status)) {
            return "";
        }
    }
    JobRecord record;
    record.id = "job-" + std::to_string(nextId_++);
    record.type = type;
    record.status = "queued";
    record.stage = "queued";
    record.message = typeName(type);
    jobs_[record.id] = record;
    queue_.push_back(record.id);
    latestId_ = record.id;
    cv_.notify_all();
    return record.id;
}

bool JobService::isTypeBusy(Type type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto busyStatus = [](const std::string& status) {
        return status == "queued" || status == "running";
    };
    for (const auto& [id, record] : jobs_) {
        (void)id;
        if (record.type == type && busyStatus(record.status)) {
            return true;
        }
    }
    return false;
}

bool JobService::isAnyHeavyJobBusy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto busyStatus = [](const std::string& status) {
        return status == "queued" || status == "running";
    };
    for (const auto& [id, record] : jobs_) {
        (void)id;
        if ((record.type == Type::Train || record.type == Type::EvaluateTrain || record.type == Type::EvaluateGallery) &&
            busyStatus(record.status)) {
            return true;
        }
    }
    return false;
}

void JobService::updateProgress(const std::string& id, const ProgressSnapshot& snapshot) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(id);
    if (it == jobs_.end()) return;
    it->second.stage = snapshot.stage;
    it->second.completed = snapshot.completed;
    it->second.total = snapshot.total;
    it->second.message = snapshot.message;
}

std::optional<JobService::JobRecord> JobService::get(const std::string& id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(id);
    if (it == jobs_.end()) return std::nullopt;
    return it->second;
}

std::optional<JobService::JobRecord> JobService::latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (latestId_.empty()) return std::nullopt;
    auto it = jobs_.find(latestId_);
    if (it == jobs_.end()) return std::nullopt;
    return it->second;
}

void JobService::workerLoop() {
    while (true) {
        std::string id;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&]() { return stop_ || !queue_.empty(); });
            if (stop_) break;
            id = queue_.front();
            queue_.pop_front();
            auto it = jobs_.find(id);
            if (it != jobs_.end()) {
                it->second.status = "running";
                it->second.startedAt = timestampNow();
            }
        }
        JobRecord record;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            record = jobs_.at(id);
        }
        runJob(record);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            jobs_[id] = record;
            latestId_ = id;
        }
    }
}

void JobService::runJob(JobRecord& record) {
    const auto start = std::chrono::steady_clock::now();
    try {
        JobProgressSink sink(*this, record.id);
        record.resultJson = model_.runJob(record.type, &sink);
        record.status = "succeeded";
        record.stage = "done";
        record.message = "完成";
    } catch (const std::exception& ex) {
        record.status = "failed";
        record.stage = "failed";
        record.error = ex.what();
        record.message = ex.what();
    }
    record.durationSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = jobs_.find(record.id);
        if (it != jobs_.end()) {
            it->second.status = record.status;
            it->second.stage = record.stage;
            it->second.completed = record.completed = std::max(record.completed, it->second.completed);
            it->second.total = record.total = std::max(record.total, it->second.total);
            it->second.message = record.message;
            it->second.startedAt = record.startedAt;
            it->second.durationSeconds = record.durationSeconds;
            it->second.resultJson = record.resultJson;
            it->second.error = record.error;
        }
    }
}

std::string JobService::typeName(Type type) {
    switch (type) {
        case Type::Train: return "train";
        case Type::EvaluateTrain: return "evaluate_train";
        case Type::EvaluateGallery: return "evaluate_gallery";
    }
    return "unknown";
}

std::string JobService::jobRecordJson(const JobRecord& record) const {
    std::ostringstream out;
    out << "{"
        << q("id") << ":" << q(record.id) << ","
        << q("type") << ":" << q(typeName(record.type)) << ","
        << q("status") << ":" << q(record.status) << ","
        << q("stage") << ":" << q(record.stage) << ","
        << q("completed") << ":" << record.completed << ","
        << q("total") << ":" << record.total << ","
        << q("message") << ":" << q(record.message) << ","
        << q("started_at") << ":" << q(record.startedAt) << ","
        << q("duration_seconds") << ":" << number(roundTo(record.durationSeconds, 3), 3);
    if (!record.error.empty()) {
        out << "," << q("error") << ":" << q(record.error);
    }
    if (!record.resultJson.empty() && record.status == "succeeded") {
        out << "," << q("result") << ":" << record.resultJson;
    }
    out << "}";
    return out.str();
}

std::string JobService::jobJson(const JobRecord& record) const {
    std::ostringstream out;
    out << "{"
        << q("ok") << ":true,"
        << q("job") << ":" << jobRecordJson(record)
        << "}";
    return out.str();
}

std::string JobService::latestJson() const {
    auto record = latest();
    if (!record) {
        return "{}";
    }
    return jobRecordJson(*record);
}

FaceGuardModel::FaceGuardModel(fs::path root)
    : root_(std::move(root)),
      modelPath_(root_ / "models" / "faceguard_cpp_model.yml"),
      yunetPath_(root_ / "resources" / "models"),
      sfacePath_(root_ / "resources" / "models"),
      traditionalEngine_(std::make_unique<TraditionalRecognitionEngine>()),
      enhancedEngine_(std::make_unique<SFaceRecognitionEngine>()),
      trainingService_(std::make_unique<TrainingService>(root_)),
      evaluationService_(std::make_unique<EvaluationService>(root_)),
      datasetCatalog_(std::make_unique<DatasetCatalogService>(root_)) {
    traditionalEngine_->prepare(root_);
    enhancedEngine_->prepare(root_);
    jobs_ = std::make_unique<JobService>(*this);
}

FaceGuardModel::~FaceGuardModel() = default;

std::vector<FaceGuardModel::ImageRow> FaceGuardModel::listFeretImages(const fs::path& dataDir) const {
    return FeretDataset().list(dataDir);
}

std::pair<std::vector<FaceGuardModel::ImageRow>, std::vector<FaceGuardModel::ImageRow>>
FaceGuardModel::splitFeret(const fs::path& dataDir, int trainPerId) const {
    return FeretDataset().split(dataDir, trainPerId);
}

std::string FaceGuardModel::normalizeBank(const std::string& bank) const {
    if (bank.empty() || bank == "gallery") return "gallery";
    if (bank == "train") return "train";
    throw std::runtime_error("invalid recognition bank: " + bank);
}

std::string FaceGuardModel::relativePath(const fs::path& path) const {
    const fs::path lexical = path.lexically_relative(root_);
    const std::string lexicalText = lexical.generic_string();
    if (!lexicalText.empty() && lexicalText.rfind("..", 0) != 0) {
        return lexicalText;
    }
    try {
        return fs::relative(path, root_).generic_string();
    } catch (...) {
        return path.generic_string();
    }
}

std::string FaceGuardModel::imageToDataUrl(const cv::Mat& grayOrBgr) const {
    return imageToDataUrlLocal(grayOrBgr);
}

bool FaceGuardModel::activatePreferredEngine(const std::string& requested) {
    snapshot_.preferredEngine = requested.empty() ? "auto" : requested;
    if (requested == "sface" && enhancedEngine_->available()) {
        snapshot_.activeEngine = "sface";
        snapshot_.activeEngineMode = "enhanced";
        snapshot_.engineReason = "用户指定使用 SFace";
        return true;
    }
    if ((requested == "auto" || requested.empty()) && enhancedEngine_->available() &&
        snapshot_.enhancedTrainCleanAccuracy > snapshot_.traditionalTrainCleanAccuracy) {
        snapshot_.activeEngine = "sface";
        snapshot_.activeEngineMode = "enhanced";
        snapshot_.engineReason = "增强引擎 clean 指标更高";
        return true;
    }
    snapshot_.activeEngine = "traditional";
    snapshot_.activeEngineMode = "baseline";
    snapshot_.engineReason = enhancedEngine_->available()
        ? "传统基线为默认指标"
        : enhancedEngine_->unavailableReason();
    return false;
}

std::string FaceGuardModel::train(const fs::path& dataDirArg, int components, int trainPerId) {
    (void)components;
    const auto start = std::chrono::steady_clock::now();
    TrainOptions options;
    options.dataDir = dataDirArg.empty() ? root_ / "data" / "feret" : dataDirArg;
    options.trainPerId = trainPerId;
    options.preferredEngine = preferredEngine_;

    TrainingService::Result result = trainingService_->train(options, *traditionalEngine_, *enhancedEngine_, nullptr);

    std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
    traditionalTrainBank_ = cloneBank(result.traditionalTrain);
    traditionalGalleryBank_ = cloneBank(result.traditionalGallery);
    enhancedTrainBank_ = cloneBank(result.enhancedTrain);
    enhancedGalleryBank_ = cloneBank(result.enhancedGallery);
    unknownThreshold_ = result.traditionalThreshold;
    enhancedUnknownThreshold_ = result.enhancedThreshold;
    snapshot_.traditionalTrainCleanAccuracy = result.traditionalCleanAccuracy;
    snapshot_.enhancedTrainCleanAccuracy = result.enhancedCleanAccuracy;
    snapshot_.trainCleanAccuracy = result.selectedEngine == "sface" ? result.enhancedCleanAccuracy : result.traditionalCleanAccuracy;
    snapshot_.preferredEngine = preferredEngine_;
    snapshot_.activeEngine = result.selectedEngine;
    snapshot_.activeEngineMode = result.selectedEngineMode;
    snapshot_.engineReason = result.selectionReason;
    loaded_ = true;
    createdAt_ = timestampNow();
    datasetDir_ = relativePath(options.dataDir);
    auto [trainRows, testRows] = splitFeret(options.dataDir, trainPerId);
    auto galleryRows = listFeretImages(options.dataDir);
    std::set<std::string> subjects;
    for (const auto& row : trainRows) subjects.insert(row.label);
    subjects_ = static_cast<int>(subjects.size());
    trainImages_ = static_cast<int>(trainRows.size());
    templateImages_ = static_cast<int>(traditionalTrainBank_.labels.size());
    galleryImages_ = static_cast<int>(galleryRows.size());
    testImages_ = static_cast<int>(testRows.size());
    trainPerId_ = trainPerId;
    trainSeconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    ++modelRevision_;
    persistModel();
    return metadataJson();
}

// 从 models/faceguard_cpp_model.yml 恢复 PCA、模板矩阵、阈值与引擎元数据。
bool FaceGuardModel::load() {
    std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
    if (!fs::exists(modelPath_)) {
        loaded_ = false;
        return false;
    }
    cv::FileStorage fsIn(modelPath_.string(), cv::FileStorage::READ);
    if (!fsIn.isOpened()) {
        loaded_ = false;
        return false;
    }

    cv::Mat mean;
    cv::Mat pcaComponents;
    cv::Mat trainPca;
    cv::Mat trainLbp;
    cv::Mat trainGabor;
    cv::Mat galleryPca;
    cv::Mat galleryLbp;
    cv::Mat galleryGabor;
    fsIn["mean"] >> mean;
    fsIn["pca_components"] >> pcaComponents;
    fsIn["train_pca"] >> trainPca;
    fsIn["train_lbp"] >> trainLbp;
    fsIn["train_gabor"] >> trainGabor;
    fsIn["gallery_pca"] >> galleryPca;
    fsIn["gallery_lbp"] >> galleryLbp;
    fsIn["gallery_gabor"] >> galleryGabor;

    traditionalTrainBank_.pca = trainPca.clone();
    traditionalTrainBank_.lbp = trainLbp.clone();
    traditionalTrainBank_.gabor = trainGabor.clone();
    traditionalTrainBank_.labels = readStringList(fsIn["train_labels"]);
    traditionalTrainBank_.paths = readStringList(fsIn["train_paths"]);
    traditionalTrainBank_.subsets = readStringList(fsIn["train_subsets"]);
    traditionalGalleryBank_.pca = galleryPca.clone();
    traditionalGalleryBank_.lbp = galleryLbp.clone();
    traditionalGalleryBank_.gabor = galleryGabor.clone();
    traditionalGalleryBank_.labels = readStringList(fsIn["gallery_labels"]);
    traditionalGalleryBank_.paths = readStringList(fsIn["gallery_paths"]);
    traditionalGalleryBank_.subsets = readStringList(fsIn["gallery_subsets"]);
    if (traditionalTrainBank_.subsets.empty()) {
        traditionalTrainBank_.subsets.assign(traditionalTrainBank_.labels.size(), "train");
    }
    if (traditionalGalleryBank_.subsets.empty()) {
        traditionalGalleryBank_.subsets.assign(traditionalGalleryBank_.labels.size(), "gallery");
    }

    fsIn["enhanced_train_embedding"] >> enhancedTrainBank_.embedding;
    fsIn["enhanced_gallery_embedding"] >> enhancedGalleryBank_.embedding;
    enhancedTrainBank_.labels = readStringList(fsIn["enhanced_train_labels"]);
    enhancedTrainBank_.paths = readStringList(fsIn["enhanced_train_paths"]);
    enhancedTrainBank_.subsets = readStringList(fsIn["enhanced_train_subsets"]);
    enhancedTrainBank_.identityLabels = readStringList(fsIn["enhanced_train_identity_labels"]);
    fsIn["enhanced_train_identity_embedding"] >> enhancedTrainBank_.identityEmbedding;
    enhancedGalleryBank_.labels = readStringList(fsIn["enhanced_gallery_labels"]);
    enhancedGalleryBank_.paths = readStringList(fsIn["enhanced_gallery_paths"]);
    enhancedGalleryBank_.subsets = readStringList(fsIn["enhanced_gallery_subsets"]);
    enhancedGalleryBank_.identityLabels = readStringList(fsIn["enhanced_gallery_identity_labels"]);
    fsIn["enhanced_gallery_identity_embedding"] >> enhancedGalleryBank_.identityEmbedding;
    if (enhancedTrainBank_.subsets.empty()) enhancedTrainBank_.subsets.assign(enhancedTrainBank_.labels.size(), "train");
    if (enhancedGalleryBank_.subsets.empty()) enhancedGalleryBank_.subsets.assign(enhancedGalleryBank_.labels.size(), "gallery");

    createdAt_ = readOptionalString(fsIn["created_at"]);
    dataset_ = readOptionalString(fsIn["dataset"], dataset_);
    datasetDir_ = readOptionalString(fsIn["dataset_dir"], datasetDir_);
    subjects_ = readOptionalInt(fsIn["subjects"], subjects_);
    trainImages_ = readOptionalInt(fsIn["train_images"], trainImages_);
    templateImages_ = readOptionalInt(fsIn["template_images"], static_cast<int>(traditionalTrainBank_.labels.size()));
    galleryImages_ = readOptionalInt(fsIn["gallery_images"], galleryImages_);
    testImages_ = readOptionalInt(fsIn["test_images"], testImages_);
    trainPerId_ = readOptionalInt(fsIn["train_per_id"], trainPerId_);
    unknownThreshold_ = readOptionalDouble(fsIn["unknown_threshold"], unknownThreshold_);
    enhancedUnknownThreshold_ = readOptionalDouble(fsIn["enhanced_unknown_threshold"], enhancedUnknownThreshold_);
    trainSeconds_ = readOptionalDouble(fsIn["train_seconds"], trainSeconds_);
    preferredEngine_ = readOptionalString(fsIn["preferred_engine"], "auto");
    snapshot_.activeEngine = readOptionalString(fsIn["active_engine"], "traditional");
    snapshot_.activeEngineMode = readOptionalString(fsIn["active_engine_mode"], "baseline");
    snapshot_.engineReason = readOptionalString(fsIn["active_engine_reason"], enhancedEngine_->unavailableReason());
    snapshot_.preferredEngine = preferredEngine_;
    snapshot_.traditionalTrainCleanAccuracy = readOptionalDouble(fsIn["traditional_train_clean_accuracy"], 0.0);
    snapshot_.enhancedTrainCleanAccuracy = readOptionalDouble(fsIn["enhanced_train_clean_accuracy"], 0.0);
    snapshot_.trainCleanAccuracy = readOptionalDouble(fsIn["selected_train_clean_accuracy"], snapshot_.traditionalTrainCleanAccuracy);
    snapshot_.galleryAccuracy = readOptionalDouble(fsIn["gallery_accuracy"], snapshot_.galleryAccuracy);

    std::map<std::string, double> scales = {
        {"pca", readOptionalDouble(fsIn["scale_pca"], 1.0)},
        {"lbp", readOptionalDouble(fsIn["scale_lbp"], 1.0)},
        {"gabor", readOptionalDouble(fsIn["scale_gabor"], 1.0)}
    };
    const int pcaComponentsCount = readOptionalInt(fsIn["pca_components_count"], pcaComponents.rows);
    traditionalEngine_->prepare(root_);
    traditionalEngine_->loadState(
        mean, pcaComponents, pcaComponentsCount, scales,
        readOptionalString(fsIn["train_strategy"], "legacy_min"),
        readOptionalString(fsIn["strategy_selection"], "{}"),
        readOptionalInt(fsIn["strategy_selection_total"], 0),
        readOptionalInt(fsIn["strategy_legacy_correct"], 0),
        readOptionalInt(fsIn["strategy_aggregate_correct"], 0));
    enhancedEngine_->prepare(root_);
    loaded_ = !traditionalTrainBank_.pca.empty() && !traditionalGalleryBank_.pca.empty();
    hydrateSnapshotFromOutputs();
    return loaded_;
}

void FaceGuardModel::persistModel() {
    fs::create_directories(modelPath_.parent_path());
    cv::FileStorage fsOut(modelPath_.string(), cv::FileStorage::WRITE);
    fsOut << "mean" << traditionalEngine_->mean();
    fsOut << "pca_components" << traditionalEngine_->pcaComponents();
    fsOut << "train_pca" << traditionalTrainBank_.pca;
    fsOut << "train_lbp" << traditionalTrainBank_.lbp;
    fsOut << "train_gabor" << traditionalTrainBank_.gabor;
    fsOut << "gallery_pca" << traditionalGalleryBank_.pca;
    fsOut << "gallery_lbp" << traditionalGalleryBank_.lbp;
    fsOut << "gallery_gabor" << traditionalGalleryBank_.gabor;
    writeStringList(fsOut, "train_labels", traditionalTrainBank_.labels);
    writeStringList(fsOut, "train_paths", traditionalTrainBank_.paths);
    writeStringList(fsOut, "train_subsets", traditionalTrainBank_.subsets);
    writeStringList(fsOut, "gallery_labels", traditionalGalleryBank_.labels);
    writeStringList(fsOut, "gallery_paths", traditionalGalleryBank_.paths);
    writeStringList(fsOut, "gallery_subsets", traditionalGalleryBank_.subsets);

    fsOut << "enhanced_train_embedding" << enhancedTrainBank_.embedding;
    fsOut << "enhanced_train_identity_embedding" << enhancedTrainBank_.identityEmbedding;
    writeStringList(fsOut, "enhanced_train_labels", enhancedTrainBank_.labels);
    writeStringList(fsOut, "enhanced_train_paths", enhancedTrainBank_.paths);
    writeStringList(fsOut, "enhanced_train_subsets", enhancedTrainBank_.subsets);
    writeStringList(fsOut, "enhanced_train_identity_labels", enhancedTrainBank_.identityLabels);
    fsOut << "enhanced_gallery_embedding" << enhancedGalleryBank_.embedding;
    fsOut << "enhanced_gallery_identity_embedding" << enhancedGalleryBank_.identityEmbedding;
    writeStringList(fsOut, "enhanced_gallery_labels", enhancedGalleryBank_.labels);
    writeStringList(fsOut, "enhanced_gallery_paths", enhancedGalleryBank_.paths);
    writeStringList(fsOut, "enhanced_gallery_subsets", enhancedGalleryBank_.subsets);
    writeStringList(fsOut, "enhanced_gallery_identity_labels", enhancedGalleryBank_.identityLabels);

    fsOut << "created_at" << createdAt_;
    fsOut << "dataset" << dataset_;
    fsOut << "dataset_dir" << datasetDir_;
    fsOut << "subjects" << subjects_;
    fsOut << "train_images" << trainImages_;
    fsOut << "template_images" << templateImages_;
    fsOut << "gallery_images" << galleryImages_;
    fsOut << "test_images" << testImages_;
    fsOut << "train_per_id" << trainPerId_;
    fsOut << "pca_components_count" << traditionalEngine_->pcaComponentsCount();
    fsOut << "unknown_threshold" << unknownThreshold_;
    fsOut << "enhanced_unknown_threshold" << enhancedUnknownThreshold_;
    fsOut << "train_seconds" << trainSeconds_;
    fsOut << "train_strategy" << traditionalEngine_->trainStrategy();
    fsOut << "strategy_selection" << traditionalEngine_->strategySelectionJson();
    fsOut << "strategy_selection_total" << traditionalEngine_->strategySelectionTotal();
    fsOut << "strategy_legacy_correct" << traditionalEngine_->strategyLegacyCorrect();
    fsOut << "strategy_aggregate_correct" << traditionalEngine_->strategyAggregateCorrect();
    fsOut << "scale_pca" << traditionalEngine_->scales().at("pca");
    fsOut << "scale_lbp" << traditionalEngine_->scales().at("lbp");
    fsOut << "scale_gabor" << traditionalEngine_->scales().at("gabor");
    fsOut << "preferred_engine" << preferredEngine_;
    fsOut << "active_engine" << snapshot_.activeEngine;
    fsOut << "active_engine_mode" << snapshot_.activeEngineMode;
    fsOut << "active_engine_reason" << snapshot_.engineReason;
    fsOut << "traditional_train_clean_accuracy" << snapshot_.traditionalTrainCleanAccuracy;
    fsOut << "enhanced_train_clean_accuracy" << snapshot_.enhancedTrainCleanAccuracy;
    fsOut << "selected_train_clean_accuracy" << snapshot_.trainCleanAccuracy;
    fsOut << "gallery_accuracy" << snapshot_.galleryAccuracy;
}

// HTTP 识别门面：按 snapshot 选择 sface/traditional 引擎，并按 bank 选择 train 或 gallery 模板库。
Prediction FaceGuardModel::recognizeBgr(const cv::Mat& bgr, const RecognitionRequest& requestArg) {
    if (!loaded_ && !load()) {
        throw std::runtime_error("model is not trained");
    }
    const std::string bank = normalizeBank(requestArg.bank);
    RecognitionRequest request = requestArg;
    request.bank = bank;

    std::shared_lock<std::shared_mutex> lock(stateRwMutex_);
    const bool useEnhanced = snapshot_.activeEngine == "sface" && enhancedEngine_->available() &&
        ((bank == "train" && !enhancedTrainBank_.embedding.empty()) || (bank == "gallery" && !enhancedGalleryBank_.embedding.empty()));
    if (useEnhanced) {
        return enhancedEngine_->recognize(bgr, request, enhancedTrainBank_, enhancedGalleryBank_, enhancedUnknownThreshold_, false, nullptr);
    }
    return traditionalEngine_->recognize(bgr, request, traditionalTrainBank_, traditionalGalleryBank_, unknownThreshold_, false, nullptr);
}

Prediction FaceGuardModel::recognizeDatasetItem(const std::string& bank,
                                                const std::string& subset,
                                                const std::string& pathToken) {
    const auto row = datasetCatalog_->resolveToken(bank, subset, pathToken);
    if (!row) {
        throw std::runtime_error("dataset item not found");
    }
    cv::Mat bgr = cv::imread(row->path.string(), cv::IMREAD_COLOR);
    if (bgr.empty()) {
        throw std::runtime_error("failed to read dataset image");
    }
    RecognitionRequest request;
    request.bank = bank;
    request.subset = subset;
    request.builtinSample = true;
    request.relaxBuiltinReject = bank == "train";
    Prediction prediction = recognizeBgr(bgr, request);
    prediction.matchedSubset = subset;
    return prediction;
}

DatasetPage FaceGuardModel::datasetItems(const std::string& bank,
                                         const std::string& subset,
                                         const std::string& query,
                                         int page,
                                         int pageSize) const {
    return datasetCatalog_->page(bank, subset, query, page, pageSize);
}

std::vector<GalleryItem> FaceGuardModel::sampleGallery(int n) const {
    std::vector<GalleryItem> out;
    auto rows = listFeretImages(root_ / "data" / "feret");
    if (rows.empty()) {
        return out;
    }
    const size_t step = std::max<size_t>(1, rows.size() / static_cast<size_t>(std::max(1, n)));
    for (size_t i = 0; i < rows.size() && static_cast<int>(out.size()) < n; i += step) {
        cv::Mat raw = cv::imread(rows[i].path.string(), cv::IMREAD_GRAYSCALE);
        if (raw.empty()) continue;
        ImagePreprocessor preprocessor(kImageWidth, kImageHeight);
        cv::Mat gray = preprocessor.normalize(raw, true, 1.0);
        out.push_back({rows[i].label, relativePath(rows[i].path), imageToDataUrl(gray)});
    }
    return out;
}

EvaluationResult FaceGuardModel::evaluate(const fs::path& dataDirArg,
                                          const std::vector<std::string>& conditionsArg,
                                          int limitPerCondition) {
    if (!loaded_ && !load()) {
        throw std::runtime_error("model is not trained");
    }
    std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
    EvaluationOptions options;
    options.dataDir = dataDirArg.empty() ? root_ / "data" / "feret" : dataDirArg;
    options.conditions = conditionsArg;
    options.limitPerCondition = limitPerCondition;
    EvaluationResult result = (snapshot_.activeEngine == "sface" && enhancedEngine_->available())
        ? evaluationService_->evaluateSFace(options, *enhancedEngine_, enhancedTrainBank_, enhancedUnknownThreshold_, nullptr)
        : evaluationService_->evaluateTraditional(options, *traditionalEngine_, traditionalTrainBank_, unknownThreshold_, nullptr);
    result.modelJson = metadataJson();
    fs::create_directories(root_ / "outputs");
    std::ofstream out(root_ / "outputs" / "evaluation_cpp.json");
    out << evaluationJson(result);
    updateSnapshotFromEvaluation(result);
    persistModel();
    return result;
}

EvaluationResult FaceGuardModel::evaluateGallery(const fs::path& dataDirArg, int limit) {
    (void)limit;
    if (!loaded_ && !load()) {
        throw std::runtime_error("model is not trained");
    }
    std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
    EvaluationResult result = (snapshot_.activeEngine == "sface" && enhancedEngine_->available())
        ? evaluationService_->evaluateGallerySFace(dataDirArg.empty() ? root_ / "data" / "feret" : dataDirArg,
                                                   *enhancedEngine_, enhancedGalleryBank_, nullptr)
        : evaluationService_->evaluateGalleryTraditional(dataDirArg.empty() ? root_ / "data" / "feret" : dataDirArg,
                                                         *traditionalEngine_, traditionalGalleryBank_, nullptr);
    result.modelJson = metadataJson();
    fs::create_directories(root_ / "outputs");
    std::ofstream out(root_ / "outputs" / "evaluation_gallery_cpp.json");
    out << evaluationJson(result);
    updateSnapshotFromEvaluation(result);
    persistModel();
    return result;
}

void FaceGuardModel::updateSnapshotFromEvaluation(const EvaluationResult& result) {
    for (const auto& row : result.rows) {
        if (row.condition == "clean" && row.bank == "train") {
            snapshot_.trainCleanAccuracy = row.accuracy;
        }
        if (row.condition == "gallery_closed_set") {
            snapshot_.galleryAccuracy = row.accuracy;
        }
    }
}

void FaceGuardModel::hydrateSnapshotFromOutputs() {
    const fs::path trainEval = root_ / "outputs" / "evaluation_cpp.json";
    const fs::path galleryEval = root_ / "outputs" / "evaluation_gallery_cpp.json";
    if (const auto trainAcc = extractFirstAccuracy(trainEval, "clean")) {
        snapshot_.trainCleanAccuracy = *trainAcc;
        if (snapshot_.traditionalTrainCleanAccuracy <= 0.0) {
            snapshot_.traditionalTrainCleanAccuracy = *trainAcc;
        }
    }
    if (const auto galleryAcc = extractFirstAccuracy(galleryEval, "gallery_closed_set")) {
        snapshot_.galleryAccuracy = *galleryAcc;
    }
}

std::string FaceGuardModel::runJob(JobService::Type type, ProgressSink* progress) {
    if (type == JobService::Type::Train) {
        const auto start = std::chrono::steady_clock::now();
        TrainOptions options;
        options.dataDir = root_ / "data" / "feret";
        TrainingService::Result result = trainingService_->train(options, *traditionalEngine_, *enhancedEngine_, progress);
        {
            std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
            traditionalTrainBank_ = cloneBank(result.traditionalTrain);
            traditionalGalleryBank_ = cloneBank(result.traditionalGallery);
            enhancedTrainBank_ = cloneBank(result.enhancedTrain);
            enhancedGalleryBank_ = cloneBank(result.enhancedGallery);
            unknownThreshold_ = result.traditionalThreshold;
            enhancedUnknownThreshold_ = result.enhancedThreshold;
            snapshot_.traditionalTrainCleanAccuracy = result.traditionalCleanAccuracy;
            snapshot_.enhancedTrainCleanAccuracy = result.enhancedCleanAccuracy;
            snapshot_.trainCleanAccuracy = result.selectedEngine == "sface" ? result.enhancedCleanAccuracy : result.traditionalCleanAccuracy;
            snapshot_.activeEngine = result.selectedEngine;
            snapshot_.activeEngineMode = result.selectedEngineMode;
            snapshot_.engineReason = result.selectionReason;
            createdAt_ = timestampNow();
            datasetDir_ = "data/feret";
            auto [trainRows, testRows] = splitFeret(root_ / "data" / "feret", 4);
            auto galleryRows = listFeretImages(root_ / "data" / "feret");
            std::set<std::string> subjects;
            for (const auto& row : trainRows) subjects.insert(row.label);
            subjects_ = static_cast<int>(subjects.size());
            trainImages_ = static_cast<int>(trainRows.size());
            templateImages_ = static_cast<int>(traditionalTrainBank_.labels.size());
            galleryImages_ = static_cast<int>(galleryRows.size());
            testImages_ = static_cast<int>(testRows.size());
            trainPerId_ = 4;
            trainSeconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            loaded_ = true;
            ++modelRevision_;
            persistModel();
        }
        return "{\"ok\":true,\"metadata\":" + metadataJson() + "}";
    }
    if (type == JobService::Type::EvaluateTrain) {
        if (!loaded_ && !load()) throw std::runtime_error("model is not trained");
        TemplateBank trainBank;
        TemplateBank galleryBank;
        std::string activeEngine;
        double threshold = 1.0;
        {
            std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
            activeEngine = snapshot_.activeEngine;
            if (activeEngine == "sface" && enhancedEngine_->available()) {
                trainBank = cloneBank(enhancedTrainBank_);
                galleryBank = cloneBank(enhancedGalleryBank_);
                threshold = enhancedUnknownThreshold_;
            } else {
                activeEngine = "traditional";
                trainBank = cloneBank(traditionalTrainBank_);
                galleryBank = cloneBank(traditionalGalleryBank_);
                threshold = unknownThreshold_;
            }
        }
        EvaluationOptions options;
        options.dataDir = root_ / "data" / "feret";
        EvaluationResult result = activeEngine == "sface"
            ? evaluationService_->evaluateSFace(options, *enhancedEngine_, trainBank, threshold, progress)
            : evaluationService_->evaluateTraditional(options, *traditionalEngine_, trainBank, threshold, progress);
        {
            std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
            result.modelJson = metadataJson();
            fs::create_directories(root_ / "outputs");
            std::ofstream out(root_ / "outputs" / "evaluation_cpp.json");
            out << evaluationJson(result);
            updateSnapshotFromEvaluation(result);
            persistModel();
        }
        return evaluationJson(result);
    }

    if (!loaded_ && !load()) throw std::runtime_error("model is not trained");
    TemplateBank galleryBank;
    std::string activeEngine;
    {
        std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
        activeEngine = snapshot_.activeEngine;
        if (activeEngine == "sface" && enhancedEngine_->available()) {
            galleryBank = cloneBank(enhancedGalleryBank_);
        } else {
            activeEngine = "traditional";
            galleryBank = cloneBank(traditionalGalleryBank_);
        }
    }
    EvaluationResult result = activeEngine == "sface"
        ? evaluationService_->evaluateGallerySFace(root_ / "data" / "feret", *enhancedEngine_, galleryBank, progress)
        : evaluationService_->evaluateGalleryTraditional(root_ / "data" / "feret", *traditionalEngine_, galleryBank, progress);
    {
        std::unique_lock<std::shared_mutex> lock(stateRwMutex_);
        result.modelJson = metadataJson();
        fs::create_directories(root_ / "outputs");
        std::ofstream out(root_ / "outputs" / "evaluation_gallery_cpp.json");
        out << evaluationJson(result);
        updateSnapshotFromEvaluation(result);
        persistModel();
    }
    return evaluationJson(result);
}

std::string FaceGuardModel::metadataJson() const {
    std::ostringstream out;
    out << "{";
    out << q("created_at") << ":" << q(createdAt_) << ",";
    out << q("dataset") << ":" << q(dataset_) << ",";
    out << q("dataset_dir") << ":" << q(datasetDir_) << ",";
    out << q("subjects") << ":" << subjects_ << ",";
    out << q("train_images") << ":" << trainImages_ << ",";
    out << q("template_images") << ":" << templateImages_ << ",";
    out << q("gallery_images") << ":" << galleryImages_ << ",";
    out << q("test_images") << ":" << testImages_ << ",";
    out << q("train_per_id") << ":" << trainPerId_ << ",";
    out << q("active_engine") << ":" << q(snapshot_.activeEngine) << ",";
    out << q("active_engine_mode") << ":" << q(snapshot_.activeEngineMode) << ",";
    out << q("preferred_engine") << ":" << q(snapshot_.preferredEngine) << ",";
    out << q("engine_reason") << ":" << q(snapshot_.engineReason) << ",";
    out << q("train_seconds") << ":" << number(roundTo(trainSeconds_, 3), 3) << ",";
    out << q("latest_summary") << ":{"
        << q("train_clean_accuracy") << ":" << number(roundTo(snapshot_.trainCleanAccuracy, 5), 5) << ","
        << q("traditional_train_clean_accuracy") << ":" << number(roundTo(snapshot_.traditionalTrainCleanAccuracy, 5), 5) << ","
        << q("enhanced_train_clean_accuracy") << ":" << number(roundTo(snapshot_.enhancedTrainCleanAccuracy, 5), 5) << ","
        << q("gallery_accuracy") << ":" << number(roundTo(snapshot_.galleryAccuracy, 5), 5) << "},";
    out << q("modes") << ":{"
        << q("gallery") << ":{"
        << q("label") << ":" << q("全局检索") << ","
        << q("description") << ":" << q("FERET 1225 张图片全部登记为已知模板，用于闭集检索") << ","
        << q("images") << ":" << galleryImages_ << ","
        << q("sources") << ":[\"upload\",\"gallery\"]},"
        << q("train") << ":{"
        << q("label") << ":" << q("训练评测") << ","
        << q("description") << ":" << q("每人前 4 张训练，后 3 张测试，评估未登记图片泛化识别") << ","
        << q("train_images") << ":" << trainImages_ << ","
        << q("test_images") << ":" << testImages_ << ","
        << q("sources") << ":[\"upload\",\"train\",\"test\"]}"
        << "}";
    out << "}";
    return out.str();
}

std::string FaceGuardModel::statusJson() {
    if (!loaded_) {
        load();
    }
    std::string metadata;
    std::string activeEngine;
    bool isLoaded = false;
    {
        std::shared_lock<std::shared_mutex> lock(stateRwMutex_);
        isLoaded = loaded_;
        activeEngine = snapshot_.activeEngine;
        metadata = loaded_ ? metadataJson() : "{}";
    }
    std::ostringstream out;
    out << "{";
    const bool trainingBusy = jobs_->isTypeBusy(JobService::Type::Train);
    const bool galleryEvalBusy = jobs_->isTypeBusy(JobService::Type::EvaluateGallery);
    const bool trainEvalBusy = jobs_->isTypeBusy(JobService::Type::EvaluateTrain);
    std::uint64_t revision = 0;
    {
        std::shared_lock<std::shared_mutex> lock(stateRwMutex_);
        revision = modelRevision_;
    }
    out << q("loaded") << ":" << (isLoaded ? "true" : "false") << ",";
    out << q("model_path") << ":" << q(modelPath_.string()) << ",";
    out << q("model_revision") << ":" << revision << ",";
    out << q("training_in_progress") << ":" << (trainingBusy ? "true" : "false") << ",";
    out << q("gallery_eval_in_progress") << ":" << (galleryEvalBusy ? "true" : "false") << ",";
    out << q("train_eval_in_progress") << ":" << (trainEvalBusy ? "true" : "false") << ",";
    out << q("active_engine") << ":" << q(activeEngine) << ",";
    out << q("metadata") << ":" << metadata << ",";
    out << q("latest_job") << ":" << jobs_->latestJson() << ",";
    out << q("latest_outputs") << ":{"
        << q("train_evaluation") << ":{"
        << q("path") << ":" << q("outputs/evaluation_cpp.json") << ","
        << q("exists") << ":" << (fs::exists(root_ / "outputs" / "evaluation_cpp.json") ? "true" : "false") << "},"
        << q("gallery_evaluation") << ":{"
        << q("path") << ":" << q("outputs/evaluation_gallery_cpp.json") << ","
        << q("exists") << ":" << (fs::exists(root_ / "outputs" / "evaluation_gallery_cpp.json") ? "true" : "false") << "}"
        << "}";
    out << "}";
    return out.str();
}

std::string FaceGuardModel::evaluationJson(const EvaluationResult& result) const {
    std::ostringstream out;
    out << "{";
    out << q("model") << ":" << result.modelJson << ",";
    out << q("engine") << ":" << q(result.engine) << ",";
    out << q("results") << ":[";
    for (size_t i = 0; i < result.rows.size(); ++i) {
        const auto& r = result.rows[i];
        if (i) out << ",";
        out << "{"
            << q("condition") << ":" << q(r.condition) << ","
            << q("bank") << ":" << q(r.bank) << ","
            << q("strategy") << ":" << q(r.strategy) << ","
            << q("engine") << ":" << q(r.engine) << ","
            << q("total") << ":" << r.total << ","
            << q("correct") << ":" << r.correct << ","
            << q("accuracy") << ":" << number(roundTo(r.accuracy, 5), 5) << ","
            << q("legacy_correct") << ":" << r.legacyCorrect << ","
            << q("legacy_accuracy") << ":" << number(roundTo(r.legacyAccuracy, 5), 5) << ","
            << q("avg_confidence") << ":" << number(roundTo(r.avgConfidence, 5), 5) << ","
            << q("avg_margin") << ":" << number(roundTo(r.avgMargin, 5), 5) << ","
            << q("duration_seconds") << ":" << number(roundTo(r.durationSeconds, 3), 3) << ","
            << q("baseline_compare") << ":{"
            << q("traditional_train_clean_accuracy") << ":" << number(roundTo(snapshot_.traditionalTrainCleanAccuracy, 5), 5) << ","
            << q("enhanced_train_clean_accuracy") << ":" << number(roundTo(snapshot_.enhancedTrainCleanAccuracy, 5), 5) << "},"
            << q("failures") << ":[]"
            << "}";
    }
    out << "]}";
    return out.str();
}

std::string FaceGuardModel::predictionJson(const Prediction& p, bool includeThreshold) const {
    std::ostringstream out;
    out << "{";
    out << q("label") << ":" << q(p.label) << ",";
    out << q("raw_label") << ":" << q(p.rawLabel) << ",";
    out << q("known") << ":" << (p.known ? "true" : "false") << ",";
    out << q("builtin_sample") << ":" << (p.builtinSample ? "true" : "false") << ",";
    out << q("score") << ":" << number(p.score, 5) << ",";
    if (includeThreshold) {
        out << q("threshold") << ":" << number(p.threshold, 5) << ",";
    }
    out << q("confidence") << ":" << number(p.confidence, 5) << ",";
    out << q("margin") << ":" << number(p.margin, 5) << ",";
    out << q("alignment_angle") << ":" << number(p.alignmentAngle, 2) << ",";
    out << q("bank") << ":" << q(p.bank) << ",";
    out << q("subset") << ":" << q(p.subset) << ",";
    out << q("strategy") << ":" << q(p.strategy) << ",";
    out << q("engine") << ":" << q(p.engine) << ",";
    out << q("engine_mode") << ":" << q(p.engineMode) << ",";
    out << q("matched_path") << ":" << q(p.matchedPath) << ",";
    out << q("matched_subset") << ":" << q(p.matchedSubset) << ",";
    out << q("quality") << ":{"
        << q("acceptable") << ":" << (p.quality.acceptable ? "true" : "false") << ","
        << q("low_light") << ":" << (p.quality.lowLight ? "true" : "false") << ","
        << q("blurry") << ":" << (p.quality.blurry ? "true" : "false") << ","
        << q("face_too_small") << ":" << (p.quality.faceTooSmall ? "true" : "false") << ","
        << q("brightness") << ":" << number(roundTo(p.quality.brightness, 2), 2) << ","
        << q("sharpness") << ":" << number(roundTo(p.quality.sharpness, 2), 2) << ","
        << q("note") << ":" << q(p.quality.note)
        << "},";
    out << q("detection") << ":{"
        << q("method") << ":" << q(p.detection.method) << ","
        << q("score") << ":" << number(roundTo(p.detection.score, 4), 4) << ","
        << q("box") << ":[";
    for (size_t i = 0; i < p.detection.box.size(); ++i) {
        if (i) out << ",";
        out << p.detection.box[i];
    }
    out << "],";
    out << q("input_shape") << ":[";
    for (size_t i = 0; i < p.detection.inputShape.size(); ++i) {
        if (i) out << ",";
        out << p.detection.inputShape[i];
    }
    out << "]},";
    out << q("top5") << ":[";
    for (size_t i = 0; i < p.top5.size(); ++i) {
        const auto& c = p.top5[i];
        if (i) out << ",";
        out << "{"
            << q("label") << ":" << q(c.label) << ","
            << q("score") << ":" << number(c.score, 5) << ","
            << q("confidence") << ":" << number(c.confidence, 5) << ","
            << q("train_path") << ":" << q(c.trainPath)
            << "}";
    }
    out << "],";
    out << q("face_preview") << ":" << q(p.facePreview);
    out << "}";
    return out.str();
}

std::string FaceGuardModel::galleryJson(const std::vector<GalleryItem>& items) const {
    std::ostringstream out;
    out << "{";
    out << q("items") << ":[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out << ",";
        out << "{"
            << q("label") << ":" << q(items[i].label) << ","
            << q("path") << ":" << q(items[i].path) << ","
            << q("image") << ":" << q(items[i].imageDataUrl)
            << "}";
    }
    out << "]}";
    return out.str();
}

std::string FaceGuardModel::datasetPageJson(const DatasetPage& page) const {
    std::ostringstream out;
    out << "{";
    out << q("ok") << ":true,";
    out << q("bank") << ":" << q(page.bank) << ",";
    out << q("subset") << ":" << q(page.subset) << ",";
    out << q("query") << ":" << q(page.query) << ",";
    out << q("page") << ":" << page.page << ",";
    out << q("page_size") << ":" << page.pageSize << ",";
    out << q("total") << ":" << page.total << ",";
    out << q("items") << ":[";
    for (size_t i = 0; i < page.items.size(); ++i) {
        if (i) out << ",";
        const auto& item = page.items[i];
        out << "{"
            << q("id") << ":" << q(item.id) << ","
            << q("label") << ":" << q(item.label) << ","
            << q("subset") << ":" << q(item.subset) << ","
            << q("path_token") << ":" << q(item.pathToken) << ","
            << q("thumb_url") << ":" << q(item.thumbUrl)
            << "}";
    }
    out << "]}";
    return out.str();
}

std::string FaceGuardModel::latestSummaryJson() const {
    std::ostringstream out;
    out << "{"
        << q("active_engine") << ":" << q(snapshot_.activeEngine) << ","
        << q("traditional_train_clean_accuracy") << ":" << number(roundTo(snapshot_.traditionalTrainCleanAccuracy, 5), 5) << ","
        << q("enhanced_train_clean_accuracy") << ":" << number(roundTo(snapshot_.enhancedTrainCleanAccuracy, 5), 5) << ","
        << q("train_clean_accuracy") << ":" << number(roundTo(snapshot_.trainCleanAccuracy, 5), 5) << ","
        << q("gallery_accuracy") << ":" << number(roundTo(snapshot_.galleryAccuracy, 5), 5)
        << "}";
    return out.str();
}

namespace {

struct ModelLabModuleDef {
    std::string id;
    std::string title;
    std::string summary;
    std::string relativeFile;
    std::string beginMarker;
    std::string endMarker;
    std::string language = "cpp";
};

const std::vector<ModelLabModuleDef>& modelLabModules() {
    static const std::vector<ModelLabModuleDef> modules = {
        {"pipeline_overview", "推理总览", "HTTP 上传图进入 recognizeBgr，按 bank 选择模板库与引擎。", "cpp_backend/src/model.cpp", "Prediction FaceGuardModel::recognizeBgr", "Prediction FaceGuardModel::recognizeDatasetItem", "cpp"},
        {"dataset_split", "FERET 数据切分", "每人前 4 张训练、后 3 张测试；全库 1225 用于 gallery。", "cpp_backend/src/model.cpp", "FeretDataset::split", "DatasetCatalogService::DatasetCatalogService", "cpp"},
        {"preprocess_pipeline", "预处理流水线", "统一 80×80、Gamma、CLAHE 与训练扰动。", "cpp_backend/src/model.cpp", "cv::Mat ImagePreprocessor::normalize", "QualityInfo ImagePreprocessor::assessQuality", "cpp"},
        {"pca_subspace", "PCA 特征子空间", "训练阶段在灰度图上学习均值与主成分，推理时投影。", "cpp_backend/src/model.cpp", "cv::Mat TraditionalRecognitionEngine::pcaInputRow", "cv::Mat TraditionalRecognitionEngine::lbpFeature", "cpp"},
        {"lbp_uniform_blocks", "Uniform LBP 分块", "4×4 分块 LBP 直方图，抗光照；距离用截尾卡方。", "cpp_backend/src/model.cpp", "cv::Mat TraditionalRecognitionEngine::lbpFeature", "cv::Mat TraditionalRecognitionEngine::gaborFeature", "cpp"},
        {"gabor_multiscale", "Gabor 多方向纹理", "多尺度多方向滤波能量，补充边缘与纹理。", "cpp_backend/src/model.cpp", "cv::Mat TraditionalRecognitionEngine::gaborFeature", "void TraditionalRecognitionEngine::extractFeatures", "cpp"},
        {"fusion_distance", "三路融合距离", "PCA/LBP/Gabor 按标定尺度加权求和。", "cpp_backend/src/model.cpp", "std::vector<float> TraditionalRecognitionEngine::combinedDistances", "void TraditionalRecognitionEngine::buildBank", "cpp"},
        {"threshold_calibration", "阈值与分支标定", "同身份/异身份最近邻统计，得到拒识阈值与尺度。", "cpp_backend/src/model.cpp", "TraditionalRecognitionEngine::calibrate", "std::vector<float> TraditionalRecognitionEngine::combinedDistances", "cpp"},
        {"template_bank_build", "模板库构建", "train 开启 8 类增强；gallery 仅 clean 模板。", "cpp_backend/src/model.cpp", "void TraditionalRecognitionEngine::buildBank", "void TraditionalRecognitionEngine::train", "cpp"},
        {"angle_search", "角度搜索对齐", "在 {0,±8,±12}° 上搜索最小融合距离。", "cpp_backend/src/model.cpp", "Prediction TraditionalRecognitionEngine::recognizeGray", "Prediction TraditionalRecognitionEngine::recognize", "cpp"},
        {"train_strategy_select", "训练策略选择", "clean holdout 比较 legacy_min 与 identity_top3_mean。", "cpp_backend/src/model.cpp", "std::string TraditionalRecognitionEngine::selectTrainStrategy", "void TraditionalRecognitionEngine::loadState", "cpp"},
        {"gallery_closed_set", "Gallery 闭集评测", "1225 张全登记检索，放宽拒识关注找回身份。", "cpp_backend/src/model.cpp", "EvaluationService::evaluateGalleryTraditional", "EvaluationResult EvaluationService::evaluateSFace", "cpp"},
        {"sface_embedding_path", "SFace 增强路线", "YuNet 对齐 + embedding + 模板/质心融合距离。", "cpp_backend/src/model.cpp", "Prediction SFaceRecognitionEngine::recognizeEmbedding", "Prediction SFaceRecognitionEngine::recognize", "cpp"},
        {"persist_load", "模型持久化", "faceguard_cpp_model.yml 保存 PCA、模板与策略元数据。", "cpp_backend/src/model.cpp", "bool FaceGuardModel::load", "Prediction FaceGuardModel::recognizeBgr", "cpp"},
        {"job_async_train_eval", "异步任务队列", "训练与评测串行执行，前端轮询 job 进度。", "cpp_backend/src/model.cpp", "void JobService::workerLoop", "std::string JobService::typeName", "cpp"},
    };
    return modules;
}

std::vector<std::string> readAllLines(const fs::path& file) {
    std::ifstream in(file);
    if (!in) {
        throw std::runtime_error("model lab source not found: " + file.string());
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        lines.push_back(line);
    }
    return lines;
}

int findLineIndex(const std::vector<std::string>& lines, const std::string& marker) {
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].find(marker) != std::string::npos) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::string sliceLines(const std::vector<std::string>& lines, int start, int endInclusive) {
    std::ostringstream out;
    for (int i = start; i <= endInclusive && i < static_cast<int>(lines.size()); ++i) {
        out << lines[static_cast<size_t>(i)] << '\n';
    }
    return out.str();
}

const ModelLabModuleDef* findModule(const std::string& moduleId) {
    for (const auto& mod : modelLabModules()) {
        if (mod.id == moduleId) {
            return &mod;
        }
    }
    return nullptr;
}

}  // namespace

std::string FaceGuardModel::modelSourceCatalogJson() const {
    std::ostringstream out;
    out << "{"
        << q("ok") << ":true,"
        << q("title") << ":" << q("FaceGuard Model Lab") << ","
        << q("modules") << ":[";
    const auto& modules = modelLabModules();
    for (size_t i = 0; i < modules.size(); ++i) {
        const auto& mod = modules[i];
        if (i) out << ",";
        out << "{"
            << q("id") << ":" << q(mod.id) << ","
            << q("title") << ":" << q(mod.title) << ","
            << q("summary") << ":" << q(mod.summary) << ","
            << q("file") << ":" << q(mod.relativeFile) << ","
            << q("language") << ":" << q(mod.language)
            << "}";
    }
    out << "]}";
    return out.str();
}

std::string FaceGuardModel::modelSourceSnippetJson(const std::string& moduleId, bool expandFull) const {
    const ModelLabModuleDef* mod = findModule(moduleId);
    if (!mod) {
        throw std::runtime_error("unknown model lab module: " + moduleId);
    }
    const fs::path file = root_ / mod->relativeFile;
    const std::vector<std::string> lines = readAllLines(file);
    const int begin = findLineIndex(lines, mod->beginMarker);
    if (begin < 0) {
        throw std::runtime_error("snippet begin marker not found: " + mod->beginMarker);
    }
    int end = lines.size() - 1;
    if (!mod->endMarker.empty()) {
        const int endCandidate = findLineIndex(lines, mod->endMarker);
        if (endCandidate > begin) {
            end = endCandidate - 1;
        }
    }
    constexpr int kDefaultMaxLines = 120;
    if (!expandFull && end - begin + 1 > kDefaultMaxLines) {
        end = begin + kDefaultMaxLines - 1;
    }
    const std::string content = sliceLines(lines, begin, end);
    const bool truncated = end < static_cast<int>(lines.size()) - 1
        && (!mod->endMarker.empty() ? findLineIndex(lines, mod->endMarker) > end + 1 : end - begin + 1 >= kDefaultMaxLines);

    std::ostringstream out;
    out << "{"
        << q("ok") << ":true,"
        << q("module") << ":" << q(mod->id) << ","
        << q("title") << ":" << q(mod->title) << ","
        << q("file") << ":" << q(mod->relativeFile) << ","
        << q("language") << ":" << q(mod->language) << ","
        << q("start_line") << ":" << (begin + 1) << ","
        << q("end_line") << ":" << (end + 1) << ","
        << q("truncated") << ":" << (truncated ? "true" : "false") << ","
        << q("content") << ":" << q(content)
        << "}";
    return out.str();
}


}  // namespace faceguard
