#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "faceguard/model.hpp"

namespace faceguard {

class HttpServer {
public:
    HttpServer(std::string host, int port, std::filesystem::path root, FaceGuardModel& model);
    ~HttpServer();

    int bindFirstAvailable(int attempts = 20);
    [[noreturn]] void serveForever();

private:
    struct Request {
        std::string method;
        std::string path;
        std::string query;
        std::map<std::string, std::string> headers;
        std::vector<unsigned char> body;
    };

    struct Multipart {
        std::map<std::string, std::string> fields;
        std::vector<unsigned char> image;
    };

    void dispatchClient(int clientFd);
    void workerLoop();
    void handleClient(int clientFd);
    Request readRequest(int clientFd);
    void route(int clientFd, const Request& request);

    void sendJson(int clientFd, int status, const std::string& json);
    void sendBytes(int clientFd, int status, const std::string& contentType, const std::vector<unsigned char>& bytes);
    void sendText(int clientFd, int status, const std::string& contentType, const std::string& text);
    void sendFile(int clientFd, const std::filesystem::path& path);
    void sendError(int clientFd, int status, const std::string& message);

    Multipart parseMultipart(const Request& request) const;
    std::map<std::string, std::string> parseQuery(const std::string& query) const;
    std::map<std::string, std::string> parseJsonObject(const std::vector<unsigned char>& body) const;
    std::string headerValue(const Request& request, const std::string& key) const;
    std::string mimeType(const std::filesystem::path& path) const;
    std::filesystem::path staticPathFor(const std::string& urlPath) const;

    static constexpr std::size_t kMaxRequestBodyBytes = 8 * 1024 * 1024;
    static constexpr int kMaxConcurrentWorkers = 16;

    std::string host_;
    int port_;
    int listenFd_ = -1;
    std::filesystem::path root_;
    std::filesystem::path staticRoot_;
    FaceGuardModel& model_;

    std::mutex workerMutex_;
    std::condition_variable workerCv_;
    std::atomic<int> activeWorkers_{0};
    std::deque<int> pendingClients_;
    std::vector<std::thread> workerThreads_;
    bool stopWorkers_ = false;
};

}  // namespace faceguard
