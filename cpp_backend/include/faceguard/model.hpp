#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/objdetect.hpp>
#include <opencv2/opencv.hpp>

namespace faceguard {

// FaceGuard 核心数据结构与识别流水线门面。
// 数据集切分 -> 预处理 -> 传统 PCA/LBP/Gabor 或 SFace embedding -> 模板库匹配 -> 阈值拒识。
// 公式与讲解见前端 /model-lab.html。

struct DetectionInfo {
    std::string method = "center";
    std::vector<int> box;
    std::vector<int> inputShape;
    double score = 0.0;
};

struct QualityInfo {
    bool acceptable = true;
    bool lowLight = false;
    bool blurry = false;
    bool faceTooSmall = false;
    double brightness = 0.0;
    double sharpness = 0.0;
    int faceSize = 0;
    std::string note;
};

struct Candidate {
    std::string label;
    double score = 0.0;
    double confidence = 0.0;
    std::string trainPath;
};

struct Prediction {
    std::string label;
    std::string rawLabel;
    bool known = false;
    bool builtinSample = false;
    double score = 0.0;
    double threshold = 0.0;
    double confidence = 0.0;
    double margin = 0.0;
    double alignmentAngle = 0.0;
    std::string bank;
    std::string subset = "upload";
    std::string strategy;
    std::string engine = "traditional";
    std::string engineMode = "baseline";
    std::string matchedPath;
    std::string matchedSubset;
    DetectionInfo detection;
    QualityInfo quality;
    std::vector<Candidate> top5;
    std::string facePreview;
};

struct GalleryItem {
    std::string label;
    std::string path;
    std::string imageDataUrl;
};

struct DatasetItem {
    std::string id;
    std::string label;
    std::string subset;
    std::string pathToken;
    std::string relativePath;
    std::string thumbUrl;
};

struct DatasetPage {
    std::string bank;
    std::string subset;
    std::string query;
    int page = 1;
    int pageSize = 24;
    int total = 0;
    std::vector<DatasetItem> items;
};

struct EvaluationRow {
    std::string condition;
    int total = 0;
    int correct = 0;
    int legacyCorrect = 0;
    double accuracy = 0.0;
    double legacyAccuracy = 0.0;
    double avgConfidence = 0.0;
    double avgMargin = 0.0;
    double durationSeconds = 0.0;
    std::string bank = "train";
    std::string strategy;
    std::string engine = "traditional";
};

struct EvaluationResult {
    std::string modelJson;
    std::string engine = "traditional";
    std::vector<EvaluationRow> rows;
};

struct FeretImageRow {
    std::filesystem::path path;
    std::string label;
    int index = 0;
};

struct TemplateBank {
    cv::Mat pca;
    cv::Mat lbp;
    cv::Mat gabor;
    cv::Mat embedding;
    cv::Mat identityEmbedding;
    std::vector<std::string> labels;
    std::vector<std::string> paths;
    std::vector<std::string> subsets;
    std::vector<std::string> identityLabels;
};

struct ModelSnapshot {
    std::string metadataJson;
    std::string activeEngine = "traditional";
    std::string preferredEngine = "traditional";
    std::string activeEngineMode = "baseline";
    std::string engineReason;
    double trainCleanAccuracy = 0.0;
    double traditionalTrainCleanAccuracy = 0.0;
    double enhancedTrainCleanAccuracy = 0.0;
    double galleryAccuracy = 0.0;
};

struct RecognitionRequest {
    std::string bank = "gallery";
    std::string subset = "upload";
    bool builtinSample = false;
    bool relaxBuiltinReject = false;
};

struct EvaluationOptions {
    std::filesystem::path dataDir;
    std::vector<std::string> conditions;
    int limitPerCondition = 0;
    std::string engine;
};

struct TrainOptions {
    std::filesystem::path dataDir;
    int components = 120;
    int trainPerId = 4;
    std::string preferredEngine = "auto";
};

struct ProgressSnapshot {
    std::string stage;
    int completed = 0;
    int total = 0;
    std::string message;
};

class ProgressSink {
public:
    virtual ~ProgressSink() = default;
    virtual void update(const ProgressSnapshot& snapshot) = 0;
};

class FeretDataset {
public:
    std::vector<FeretImageRow> list(const std::filesystem::path& dataDir) const;
    std::pair<std::vector<FeretImageRow>, std::vector<FeretImageRow>> split(const std::filesystem::path& dataDir,
                                                                            int trainPerId) const;
};

class DatasetCatalogService {
public:
    explicit DatasetCatalogService(std::filesystem::path root);

    DatasetPage page(const std::string& bank,
                     const std::string& subset,
                     const std::string& query,
                     int page,
                     int pageSize) const;
    std::optional<FeretImageRow> resolveToken(const std::string& bank,
                                              const std::string& subset,
                                              const std::string& pathToken) const;

private:
    std::string makeToken(const std::filesystem::path& relativePath) const;
    std::string relativePath(const std::filesystem::path& path) const;
    std::string imageToDataUrl(const cv::Mat& grayOrBgr) const;
    std::vector<FeretImageRow> rowsForSubset(const std::string& subset) const;

    std::string thumbForPath(const std::filesystem::path& path) const;

    std::filesystem::path root_;
    FeretDataset dataset_;
    mutable std::mutex cacheMutex_;
    mutable std::unordered_map<std::string, std::string> thumbCache_;
};

class ImagePreprocessor {
public:
    ImagePreprocessor(int width = 80, int height = 80);

    cv::Mat normalize(const cv::Mat& gray, bool clahe = true, double gamma = 1.0) const;
    cv::Mat perturb(const cv::Mat& gray, const std::string& kind, cv::RNG& rng) const;
    cv::Mat rotate(const cv::Mat& gray, double angle) const;
    QualityInfo assessQuality(const cv::Mat& gray, const DetectionInfo& detection) const;

private:
    int width_;
    int height_;
};

class RecognitionEngine {
public:
    virtual ~RecognitionEngine() = default;

    virtual std::string name() const = 0;
    virtual std::string mode() const = 0;
    virtual bool available() const = 0;
    virtual std::string unavailableReason() const = 0;
    virtual void prepare(const std::filesystem::path& root) = 0;
    virtual void train(const std::vector<FeretImageRow>& trainRows,
                       const std::vector<FeretImageRow>& galleryRows,
                       TemplateBank& trainBank,
                       TemplateBank& galleryBank,
                       ProgressSink* progress) = 0;
    virtual Prediction recognize(const cv::Mat& bgr,
                                 const RecognitionRequest& request,
                                 const TemplateBank& trainBank,
                                 const TemplateBank& galleryBank,
                                 double unknownThreshold,
                                 bool includeThreshold,
                                 ProgressSink* progress) = 0;
};

class TraditionalRecognitionEngine : public RecognitionEngine {
public:
    TraditionalRecognitionEngine();

    std::string name() const override;
    std::string mode() const override;
    bool available() const override;
    std::string unavailableReason() const override;
    void prepare(const std::filesystem::path& root) override;
    void train(const std::vector<FeretImageRow>& trainRows,
               const std::vector<FeretImageRow>& galleryRows,
               TemplateBank& trainBank,
               TemplateBank& galleryBank,
               ProgressSink* progress) override;
    Prediction recognize(const cv::Mat& bgr,
                         const RecognitionRequest& request,
                         const TemplateBank& trainBank,
                         const TemplateBank& galleryBank,
                         double unknownThreshold,
                         bool includeThreshold,
                         ProgressSink* progress) override;

    const cv::Mat& mean() const { return mean_; }
    const cv::Mat& pcaComponents() const { return pcaComponents_; }
    int pcaComponentsCount() const { return pcaComponentsCount_; }
    const std::map<std::string, double>& scales() const { return scales_; }
    double calibratedThreshold() const { return calibratedThreshold_; }
    std::string trainStrategy() const { return trainStrategy_; }
    std::string strategySelectionJson() const { return strategySelectionJson_; }
    int strategySelectionTotal() const { return strategySelectionTotal_; }
    int strategyLegacyCorrect() const { return strategyLegacyCorrect_; }
    int strategyAggregateCorrect() const { return strategyAggregateCorrect_; }
    cv::Mat preprocessGrayPublic(const cv::Mat& input, bool clahe = true, double gamma = 1.0) const {
        return preprocessGray(input, clahe, gamma);
    }
    Prediction recognizeGrayPublic(const cv::Mat& gray,
                                   const RecognitionRequest& request,
                                   const TemplateBank& bank,
                                   double unknownThreshold,
                                   bool includeThreshold,
                                   bool align,
                                   const std::string& strategy = "") const {
        return recognizeGray(gray, request, bank, unknownThreshold, includeThreshold, align, strategy);
    }
    std::string selectTrainStrategyPublic(const std::vector<FeretImageRow>& testRows,
                                          const TemplateBank& trainBank,
                                          double unknownThreshold,
                                          int limit = 0) {
        return selectTrainStrategy(testRows, trainBank, unknownThreshold, limit);
    }

    void loadState(const cv::Mat& mean,
                   const cv::Mat& pcaComponents,
                   int pcaComponentsCount,
                   const std::map<std::string, double>& scales,
                   const std::string& trainStrategy,
                   const std::string& strategySelectionJson,
                   int strategySelectionTotal,
                   int strategyLegacyCorrect,
                   int strategyAggregateCorrect);

private:
    using ImageRow = FeretImageRow;

    struct RawItem {
        std::filesystem::path path;
        std::string label;
        cv::Mat rawGray;
    };

    std::pair<cv::Mat, DetectionInfo> detectAndCropFace(const cv::Mat& input) const;
    cv::Mat preprocessGray(const cv::Mat& input, bool clahe = true, double gamma = 1.0) const;
    cv::Mat rotateGray(const cv::Mat& gray, double angle) const;
    cv::Mat addNoise(const cv::Mat& gray, const std::string& kind, cv::RNG& rng) const;
    cv::Mat pcaInputRow(const cv::Mat& gray) const;
    cv::Mat lbpFeature(const cv::Mat& gray) const;
    cv::Mat gaborFeature(const cv::Mat& gray) const;
    void extractFeatures(const cv::Mat& gray, cv::Mat& pcaFeature, cv::Mat& lbpFeature, cv::Mat& gaborFeature) const;
    std::pair<std::map<std::string, double>, double> calibrate(const cv::Mat& pca,
                                                               const cv::Mat& lbp,
                                                               const cv::Mat& gabor,
                                                               const std::vector<std::string>& labels) const;
    std::vector<float> combinedDistances(const TemplateBank& bank,
                                         const cv::Mat& pca,
                                         const cv::Mat& lbp,
                                         const cv::Mat& gabor) const;
    Prediction recognizeGray(const cv::Mat& gray,
                             const RecognitionRequest& request,
                             const TemplateBank& bank,
                             double unknownThreshold,
                             bool includeThreshold,
                             bool align,
                             const std::string& strategy = "") const;
    std::string selectTrainStrategy(const std::vector<ImageRow>& testRows,
                                    const TemplateBank& trainBank,
                                    double unknownThreshold,
                                    int limit = 0);
    void buildBank(const std::vector<FeretImageRow>& rows,
                   bool augment,
                   TemplateBank& bank,
                   ProgressSink* progress,
                   const std::string& stageLabel,
                   int stageOffset,
                   int stageTotal);

    bool detectFaceGray(const cv::Mat& gray, cv::Mat& bgr, DetectionInfo& info) const;

    std::filesystem::path root_;
    std::filesystem::path cascadePath_;
    mutable std::mutex cascadeMutex_;
    mutable cv::CascadeClassifier cascade_;
    mutable bool cascadeLoaded_ = false;
    mutable bool cascadeLoadFailed_ = false;
    ImagePreprocessor preprocessor_;
    cv::Mat mean_;
    cv::Mat pcaComponents_;
    std::map<std::string, double> scales_;
    int pcaComponentsCount_ = 0;
    double calibratedThreshold_ = 1.0;
    std::string trainStrategy_ = "legacy_min";
    std::string strategySelectionJson_ = "{}";
    int strategySelectionTotal_ = 0;
    int strategyLegacyCorrect_ = 0;
    int strategyAggregateCorrect_ = 0;
};

class SFaceRecognitionEngine : public RecognitionEngine {
public:
    SFaceRecognitionEngine();

    std::string name() const override;
    std::string mode() const override;
    bool available() const override;
    std::string unavailableReason() const override;
    void prepare(const std::filesystem::path& root) override;
    void train(const std::vector<FeretImageRow>& trainRows,
               const std::vector<FeretImageRow>& galleryRows,
               TemplateBank& trainBank,
               TemplateBank& galleryBank,
               ProgressSink* progress) override;
    Prediction recognize(const cv::Mat& bgr,
                         const RecognitionRequest& request,
                         const TemplateBank& trainBank,
                         const TemplateBank& galleryBank,
                         double unknownThreshold,
                         bool includeThreshold,
                         ProgressSink* progress) override;

private:
    using FaceDetector = cv::Ptr<cv::FaceDetectorYN>;
    using FaceRecognizer = cv::Ptr<cv::FaceRecognizerSF>;

    struct FaceCrop {
        cv::Mat aligned;
        DetectionInfo detection;
        QualityInfo quality;
        cv::Mat face;
    };

    FaceCrop detectAndAlign(const cv::Mat& bgr) const;
    cv::Mat embeddingForAligned(const cv::Mat& aligned) const;
    void buildBank(const std::vector<FeretImageRow>& rows,
                   const std::string& subset,
                   TemplateBank& bank,
                   ProgressSink* progress,
                   const std::string& stageLabel,
                   int stageOffset,
                   int stageTotal) const;
    void buildIdentityCentroids(TemplateBank& bank) const;
    Prediction recognizeEmbedding(const FaceCrop& crop,
                                  const RecognitionRequest& request,
                                  const TemplateBank& bank,
                                  double unknownThreshold,
                                  bool includeThreshold) const;

    std::filesystem::path root_;
    std::filesystem::path detectorPath_;
    std::filesystem::path recognizerPath_;
    mutable FaceDetector detector_;
    mutable FaceRecognizer recognizer_;
    ImagePreprocessor preprocessor_;
    bool available_ = false;
    std::string reason_;
    mutable double calibratedThreshold_ = 0.35;

public:
    double calibratedThreshold() const { return calibratedThreshold_; }
};

class RecognitionEngineFactory {
public:
    static std::unique_ptr<RecognitionEngine> create(const std::string& requestedName);
};

class TrainingService {
public:
    explicit TrainingService(std::filesystem::path root);

    struct Result {
        TemplateBank traditionalTrain;
        TemplateBank traditionalGallery;
        TemplateBank enhancedTrain;
        TemplateBank enhancedGallery;
        double traditionalThreshold = 1.0;
        double enhancedThreshold = 0.35;
        double traditionalCleanAccuracy = 0.0;
        double enhancedCleanAccuracy = 0.0;
        std::string selectedEngine = "traditional";
        std::string selectedEngineMode = "baseline";
        std::string selectionReason;
    };

    Result train(const TrainOptions& options,
                 TraditionalRecognitionEngine& traditionalEngine,
                 SFaceRecognitionEngine& enhancedEngine,
                 ProgressSink* progress);

private:
    std::filesystem::path root_;
};

class EvaluationService {
public:
    explicit EvaluationService(std::filesystem::path root);

    EvaluationResult evaluateTraditional(const EvaluationOptions& options,
                                         TraditionalRecognitionEngine& engine,
                                         const TemplateBank& trainBank,
                                         double unknownThreshold,
                                         ProgressSink* progress) const;
    EvaluationResult evaluateGalleryTraditional(const std::filesystem::path& dataDir,
                                                TraditionalRecognitionEngine& engine,
                                                const TemplateBank& galleryBank,
                                                ProgressSink* progress) const;
    EvaluationResult evaluateSFace(const EvaluationOptions& options,
                                   SFaceRecognitionEngine& engine,
                                   const TemplateBank& trainBank,
                                   double unknownThreshold,
                                   ProgressSink* progress) const;
    EvaluationResult evaluateGallerySFace(const std::filesystem::path& dataDir,
                                          SFaceRecognitionEngine& engine,
                                          const TemplateBank& galleryBank,
                                          ProgressSink* progress) const;

private:
    std::filesystem::path root_;
};

class FaceGuardModel;

class JobService {
public:
    enum class Type {
        Train,
        EvaluateTrain,
        EvaluateGallery
    };

    struct JobRecord {
        std::string id;
        Type type = Type::EvaluateTrain;
        std::string status = "queued";
        std::string stage;
        int completed = 0;
        int total = 0;
        std::string message;
        std::string startedAt;
        double durationSeconds = 0.0;
        std::string resultJson;
        std::string error;
    };

    explicit JobService(FaceGuardModel& model);
    ~JobService();

    std::string enqueue(Type type);
    bool isTypeBusy(Type type) const;
    bool isAnyHeavyJobBusy() const;
    std::optional<JobRecord> get(const std::string& id) const;
    std::optional<JobRecord> latest() const;
    std::string jobRecordJson(const JobRecord& record) const;
    std::string jobJson(const JobRecord& record) const;
    std::string latestJson() const;

private:
    class JobProgressSink : public ProgressSink {
    public:
        JobProgressSink(JobService& service, std::string jobId);
        void update(const ProgressSnapshot& snapshot) override;

    private:
        JobService& service_;
        std::string jobId_;
    };

    void workerLoop();
    void runJob(JobRecord& record);
    void updateProgress(const std::string& id, const ProgressSnapshot& snapshot);
    static std::string typeName(Type type);

    FaceGuardModel& model_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    std::map<std::string, JobRecord> jobs_;
    std::thread worker_;
    bool stop_ = false;
    std::uint64_t nextId_ = 1;
    std::string latestId_;
};

class FaceGuardModel {
public:
    explicit FaceGuardModel(std::filesystem::path root);
    ~FaceGuardModel();

    const std::filesystem::path& root() const { return root_; }
    const std::filesystem::path& modelPath() const { return modelPath_; }

    bool load();
    bool isLoaded() const { return loaded_; }
    std::uint64_t modelRevision() const { return modelRevision_; }

    std::string train(const std::filesystem::path& dataDir = {}, int components = 120, int trainPerId = 4);
    EvaluationResult evaluate(const std::filesystem::path& dataDir = {},
                              const std::vector<std::string>& conditions = {},
                              int limitPerCondition = 0);
    EvaluationResult evaluateGallery(const std::filesystem::path& dataDir = {}, int limit = 0);
    Prediction recognizeBgr(const cv::Mat& bgr,
                            const RecognitionRequest& request = {});
    Prediction recognizeDatasetItem(const std::string& bank,
                                    const std::string& subset,
                                    const std::string& pathToken);
    DatasetPage datasetItems(const std::string& bank,
                             const std::string& subset,
                             const std::string& query,
                             int page,
                             int pageSize) const;
    std::vector<GalleryItem> sampleGallery(int n = 24) const;

    std::string statusJson();
    std::string metadataJson() const;
    std::string evaluationJson(const EvaluationResult& result) const;
    std::string predictionJson(const Prediction& prediction, bool includeThreshold = false) const;
    std::string galleryJson(const std::vector<GalleryItem>& items) const;
    std::string datasetPageJson(const DatasetPage& page) const;
    std::string latestSummaryJson() const;

    // Model Lab：只读白名单目录与片段（供 /api/model-lab/* 使用）。
    std::string modelSourceCatalogJson() const;
    std::string modelSourceSnippetJson(const std::string& moduleId, bool expandFull = false) const;

    JobService& jobs() { return *jobs_; }
    std::string runJob(JobService::Type type, ProgressSink* progress);

private:
    friend class JobService;

    using ImageRow = FeretImageRow;

    std::vector<ImageRow> listFeretImages(const std::filesystem::path& dataDir) const;
    std::pair<std::vector<ImageRow>, std::vector<ImageRow>> splitFeret(const std::filesystem::path& dataDir,
                                                                       int trainPerId) const;
    std::string normalizeBank(const std::string& bank) const;
    std::string relativePath(const std::filesystem::path& path) const;
    std::string imageToDataUrl(const cv::Mat& grayOrBgr) const;
    void updateSnapshotFromEvaluation(const EvaluationResult& result);
    void hydrateSnapshotFromOutputs();
    void persistModel();
    bool activatePreferredEngine(const std::string& requested);

    std::filesystem::path root_;
    std::filesystem::path modelPath_;
    std::filesystem::path yunetPath_;
    std::filesystem::path sfacePath_;

    bool loaded_ = false;
    std::string createdAt_;
    std::string dataset_ = "FERET k175 s7 80x80";
    std::string datasetDir_ = "data/feret";
    int subjects_ = 0;
    int trainImages_ = 0;
    int templateImages_ = 0;
    int galleryImages_ = 0;
    int testImages_ = 0;
    int trainPerId_ = 4;
    double unknownThreshold_ = 1.0;
    double enhancedUnknownThreshold_ = 0.35;
    double trainSeconds_ = 0.0;
    std::string preferredEngine_ = "auto";
    ModelSnapshot snapshot_;

    TemplateBank traditionalTrainBank_;
    TemplateBank traditionalGalleryBank_;
    TemplateBank enhancedTrainBank_;
    TemplateBank enhancedGalleryBank_;

    std::unique_ptr<TraditionalRecognitionEngine> traditionalEngine_;
    std::unique_ptr<SFaceRecognitionEngine> enhancedEngine_;
    std::unique_ptr<TrainingService> trainingService_;
    std::unique_ptr<EvaluationService> evaluationService_;
    std::unique_ptr<DatasetCatalogService> datasetCatalog_;
    mutable std::shared_mutex stateRwMutex_;
    std::uint64_t modelRevision_ = 0;
    std::unique_ptr<JobService> jobs_;
};

}  // namespace faceguard
