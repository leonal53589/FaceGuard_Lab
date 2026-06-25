#include "http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

namespace faceguard {
namespace {

std::string jsonEscapeLocal(const std::string& value) {
    std::ostringstream out;
    for (unsigned char ch : value) {
        switch (ch) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << ch;
        }
    }
    return out.str();
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

std::string trim(const std::string& value) {
    const char* ws = " \t\r\n";
    const size_t first = value.find_first_not_of(ws);
    if (first == std::string::npos) {
        return "";
    }
    const size_t last = value.find_last_not_of(ws);
    return value.substr(first, last - first + 1);
}

std::string urlDecode(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '+' ) {
            out.push_back(' ');
        } else if (value[i] == '%' && i + 2 < value.size()) {
            const std::string hex = value.substr(i + 1, 2);
            char* end = nullptr;
            const long parsed = std::strtol(hex.c_str(), &end, 16);
            if (end && *end == '\0') {
                out.push_back(static_cast<char>(parsed));
                i += 2;
            } else {
                out.push_back(value[i]);
            }
        } else {
            out.push_back(value[i]);
        }
    }
    return out;
}

std::vector<unsigned char> toBytes(const std::string& text) {
    return {text.begin(), text.end()};
}

}  // namespace

HttpServer::HttpServer(std::string host, int port, fs::path root, FaceGuardModel& model)
    : host_(std::move(host)),
      port_(port),
      root_(std::move(root)),
      staticRoot_(root_ / "static"),
      model_(model) {
    const int workerCount = std::max(2, std::min(kMaxConcurrentWorkers, static_cast<int>(std::thread::hardware_concurrency())));
    workerThreads_.reserve(static_cast<size_t>(workerCount));
    for (int i = 0; i < workerCount; ++i) {
        workerThreads_.emplace_back(&HttpServer::workerLoop, this);
    }
}

HttpServer::~HttpServer() {
    {
        std::lock_guard<std::mutex> lock(workerMutex_);
        stopWorkers_ = true;
    }
    workerCv_.notify_all();
    for (auto& th : workerThreads_) {
        if (th.joinable()) {
            th.join();
        }
    }
    if (listenFd_ >= 0) {
        ::close(listenFd_);
        listenFd_ = -1;
    }
}

int HttpServer::bindFirstAvailable(int attempts) {
    for (int candidate = port_; candidate < port_ + attempts; ++candidate) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            throw std::runtime_error("socket() failed");
        }
        int opt = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(candidate));
        if (::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            throw std::runtime_error("invalid host: " + host_);
        }
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            if (::listen(fd, 16) != 0) {
                ::close(fd);
                throw std::runtime_error("listen() failed");
            }
            listenFd_ = fd;
            port_ = candidate;
            return port_;
        }
        const int err = errno;
        ::close(fd);
        if (err != EADDRINUSE) {
            throw std::runtime_error("bind() failed: " + std::string(std::strerror(err)));
        }
        std::cout << "Port " << candidate << " is already in use, trying " << candidate + 1 << "...\n";
    }
    throw std::runtime_error("no free port found");
}

[[noreturn]] void HttpServer::serveForever() {
    if (listenFd_ < 0) {
        bindFirstAvailable();
    }
    while (true) {
        sockaddr_in clientAddr{};
        socklen_t len = sizeof(clientAddr);
        int clientFd = ::accept(listenFd_, reinterpret_cast<sockaddr*>(&clientAddr), &len);
        if (clientFd < 0) {
            continue;
        }
        dispatchClient(clientFd);
    }
}

void HttpServer::handleClient(int clientFd) {
    try {
        Request request = readRequest(clientFd);
        route(clientFd, request);
    } catch (const std::exception& ex) {
        sendError(clientFd, 500, ex.what());
    }
    ::close(clientFd);
}

HttpServer::Request HttpServer::readRequest(int clientFd) {
    std::vector<unsigned char> buffer;
    unsigned char temp[8192];
    size_t headerEnd = std::string::npos;

    while (headerEnd == std::string::npos) {
        const ssize_t n = ::recv(clientFd, temp, sizeof(temp), 0);
        if (n <= 0) {
            throw std::runtime_error("failed to read request");
        }
        buffer.insert(buffer.end(), temp, temp + n);
        std::string current(buffer.begin(), buffer.end());
        headerEnd = current.find("\r\n\r\n");
        if (buffer.size() > kMaxRequestBodyBytes) {
            throw std::runtime_error("request too large");
        }
    }

    std::string headerText(buffer.begin(), buffer.begin() + static_cast<long>(headerEnd));
    std::istringstream headerStream(headerText);
    std::string line;
    Request request;
    if (!std::getline(headerStream, line)) {
        throw std::runtime_error("empty request");
    }
    {
        std::istringstream first(trim(line));
        std::string target;
        first >> request.method >> target;
        const size_t qpos = target.find('?');
        request.path = qpos == std::string::npos ? target : target.substr(0, qpos);
        request.query = qpos == std::string::npos ? "" : target.substr(qpos + 1);
    }

    while (std::getline(headerStream, line)) {
        const size_t pos = line.find(':');
        if (pos == std::string::npos) {
            continue;
        }
        const std::string key = lower(trim(line.substr(0, pos)));
        const std::string value = trim(line.substr(pos + 1));
        request.headers[key] = value;
    }

    size_t contentLength = 0;
    auto it = request.headers.find("content-length");
    if (it != request.headers.end()) {
        contentLength = static_cast<size_t>(std::stoul(it->second));
    }
    const size_t bodyStart = headerEnd + 4;
    if (buffer.size() > bodyStart) {
        request.body.insert(request.body.end(), buffer.begin() + static_cast<long>(bodyStart), buffer.end());
    }
    while (request.body.size() < contentLength) {
        const ssize_t n = ::recv(clientFd, temp, sizeof(temp), 0);
        if (n <= 0) {
            throw std::runtime_error("failed to read request body");
        }
        request.body.insert(request.body.end(), temp, temp + n);
    }
    if (request.body.size() > contentLength) {
        request.body.resize(contentLength);
    }
    return request;
}

void HttpServer::route(int clientFd, const Request& request) {
    if (request.method == "OPTIONS") {
        sendText(clientFd, 204, "text/plain", "");
        return;
    }

    if (request.method == "GET" && request.path == "/api/status") {
        sendJson(clientFd, 200, model_.statusJson());
        return;
    }
    if (request.method == "GET" && request.path == "/api/gallery") {
        sendJson(clientFd, 200, model_.galleryJson(model_.sampleGallery(24)));
        return;
    }
    if (request.method == "GET" && request.path == "/api/model-lab/catalog") {
        sendJson(clientFd, 200, model_.modelSourceCatalogJson());
        return;
    }
    if (request.method == "GET" && request.path == "/api/model-lab/snippet") {
        const auto query = parseQuery(request.query);
        const std::string moduleId = query.count("module") ? query.at("module") : "";
        if (moduleId.empty()) {
            sendError(clientFd, 400, "module is required");
            return;
        }
        const bool expand = query.count("expand") && (query.at("expand") == "1" || query.at("expand") == "true");
        try {
            sendJson(clientFd, 200, model_.modelSourceSnippetJson(moduleId, expand));
        } catch (const std::exception& ex) {
            sendError(clientFd, 400, ex.what());
        }
        return;
    }
    if (request.method == "GET" && request.path == "/api/dataset-items") {
        const auto query = parseQuery(request.query);
        const std::string bank = query.count("bank") ? query.at("bank") : "gallery";
        const std::string subset = query.count("subset") ? query.at("subset") : (bank == "train" ? "train" : "gallery");
        const std::string q = query.count("q") ? query.at("q") : "";
        const int page = query.count("page") ? std::max(1, std::stoi(query.at("page"))) : 1;
        const int pageSize = query.count("page_size") ? std::max(1, std::stoi(query.at("page_size"))) : 24;
        sendJson(clientFd, 200, model_.datasetPageJson(model_.datasetItems(bank, subset, q, page, pageSize)));
        return;
    }
    if (request.method == "GET" && request.path.rfind("/api/jobs/", 0) == 0) {
        const std::string jobId = request.path.substr(std::string("/api/jobs/").size());
        auto record = model_.jobs().get(jobId);
        if (!record) {
            sendError(clientFd, 404, "job not found");
            return;
        }
        sendJson(clientFd, 200, model_.jobs().jobJson(*record));
        return;
    }
    if (request.method == "POST" && request.path == "/api/train") {
        const std::string jobId = model_.jobs().enqueue(JobService::Type::Train);
        if (jobId.empty()) {
            sendJson(clientFd, 409, "{\"ok\":false,\"error\":\"train job already queued or running\"}");
            return;
        }
        sendJson(clientFd, 202, "{\"ok\":true,\"job_id\":\"" + jsonEscapeLocal(jobId) + "\"}");
        return;
    }
    if (request.method == "POST" && request.path == "/api/evaluate") {
        const std::string jobId = model_.jobs().enqueue(JobService::Type::EvaluateTrain);
        if (jobId.empty()) {
            sendJson(clientFd, 409, "{\"ok\":false,\"error\":\"train evaluation job already queued or running\"}");
            return;
        }
        sendJson(clientFd, 202, "{\"ok\":true,\"job_id\":\"" + jsonEscapeLocal(jobId) + "\"}");
        return;
    }
    if (request.method == "POST" && request.path == "/api/evaluate-gallery") {
        const std::string jobId = model_.jobs().enqueue(JobService::Type::EvaluateGallery);
        if (jobId.empty()) {
            sendJson(clientFd, 409, "{\"ok\":false,\"error\":\"gallery evaluation job already queued or running\"}");
            return;
        }
        sendJson(clientFd, 202, "{\"ok\":true,\"job_id\":\"" + jsonEscapeLocal(jobId) + "\"}");
        return;
    }
    if (request.method == "POST" && request.path == "/api/predict-dataset") {
        const auto fields = parseJsonObject(request.body);
        if (!fields.count("bank") || !fields.count("subset") || !fields.count("path_token")) {
            sendError(clientFd, 400, "bank, subset, path_token are required");
            return;
        }
        Prediction prediction = model_.recognizeDatasetItem(fields.at("bank"), fields.at("subset"), fields.at("path_token"));
        sendJson(clientFd, 200, "{\"ok\":true,\"prediction\":" + model_.predictionJson(prediction, false) + "}");
        return;
    }
    if (request.method == "POST" && request.path == "/api/predict") {
        if (request.body.size() > kMaxRequestBodyBytes) {
            sendError(clientFd, 413, "request body too large");
            return;
        }
        Multipart multipart = parseMultipart(request);
        if (multipart.image.empty()) {
            sendError(clientFd, 400, "missing image field");
            return;
        }
        if (multipart.image.size() > 4 * 1024 * 1024) {
            sendError(clientFd, 413, "image too large (max 4MB)");
            return;
        }
        cv::Mat bytes(1, static_cast<int>(multipart.image.size()), CV_8U, multipart.image.data());
        cv::Mat bgr = cv::imdecode(bytes, cv::IMREAD_COLOR);
        if (bgr.empty()) {
            sendError(clientFd, 400, "failed to decode image");
            return;
        }
        const std::string bank = multipart.fields.count("bank") ? multipart.fields["bank"] : "gallery";
        if (bank != "gallery" && bank != "train") {
            sendError(clientFd, 400, "bank must be gallery or train");
            return;
        }
        RecognitionRequest req;
        req.bank = bank;
        req.subset = "upload";
        req.builtinSample = false;
        req.relaxBuiltinReject = false;
        Prediction prediction = model_.recognizeBgr(bgr, req);
        sendJson(clientFd, 200, "{\"ok\":true,\"prediction\":" + model_.predictionJson(prediction, false) + "}");
        return;
    }

    if (request.method == "GET") {
        fs::path path = staticPathFor(request.path);
        if (fs::exists(path) && fs::is_regular_file(path)) {
            sendFile(clientFd, path);
            return;
        }
    }
    sendError(clientFd, 404, "not found");
}

std::string HttpServer::headerValue(const Request& request, const std::string& key) const {
    auto it = request.headers.find(lower(key));
    return it == request.headers.end() ? "" : it->second;
}

HttpServer::Multipart HttpServer::parseMultipart(const Request& request) const {
    const std::string contentType = headerValue(request, "content-type");
    const std::string marker = "boundary=";
    const size_t markerPos = contentType.find(marker);
    if (markerPos == std::string::npos) {
        throw std::runtime_error("multipart boundary missing");
    }
    std::string boundary = contentType.substr(markerPos + marker.size());
    if (!boundary.empty() && boundary.front() == '"' && boundary.back() == '"') {
        boundary = boundary.substr(1, boundary.size() - 2);
    }
    const std::string delimiter = "--" + boundary;
    const std::string body(request.body.begin(), request.body.end());
    Multipart out;

    size_t pos = body.find(delimiter);
    while (pos != std::string::npos) {
        pos += delimiter.size();
        if (pos + 2 <= body.size() && body.compare(pos, 2, "--") == 0) {
            break;
        }
        if (pos + 2 <= body.size() && body.compare(pos, 2, "\r\n") == 0) {
            pos += 2;
        }
        const size_t next = body.find(delimiter, pos);
        if (next == std::string::npos) {
            break;
        }
        std::string part = body.substr(pos, next - pos);
        if (part.size() >= 2 && part.compare(part.size() - 2, 2, "\r\n") == 0) {
            part.resize(part.size() - 2);
        }
        const size_t headerEnd = part.find("\r\n\r\n");
        if (headerEnd != std::string::npos) {
            const std::string headers = part.substr(0, headerEnd);
            const std::string data = part.substr(headerEnd + 4);
            std::smatch match;
            static const std::regex nameRe(R"fg(name="([^"]+)")fg");
            if (std::regex_search(headers, match, nameRe) && match.size() > 1) {
                const std::string name = match[1].str();
                if (name == "image") {
                    out.image.assign(data.begin(), data.end());
                } else {
                    out.fields[name] = data;
                }
            }
        }
        pos = next;
    }
    return out;
}

std::map<std::string, std::string> HttpServer::parseQuery(const std::string& query) const {
    std::map<std::string, std::string> out;
    std::istringstream stream(query);
    std::string part;
    while (std::getline(stream, part, '&')) {
        const size_t eq = part.find('=');
        const std::string key = urlDecode(eq == std::string::npos ? part : part.substr(0, eq));
        const std::string value = urlDecode(eq == std::string::npos ? "" : part.substr(eq + 1));
        if (!key.empty()) {
            out[key] = value;
        }
    }
    return out;
}

std::map<std::string, std::string> HttpServer::parseJsonObject(const std::vector<unsigned char>& body) const {
    std::map<std::string, std::string> out;
    const std::string text(body.begin(), body.end());
    static const std::regex pairRe("\"([^\"]+)\"\\s*:\\s*\"([^\"]*)\"");
    for (std::sregex_iterator it(text.begin(), text.end(), pairRe), end; it != end; ++it) {
        out[(*it)[1].str()] = (*it)[2].str();
    }
    return out;
}

fs::path HttpServer::staticPathFor(const std::string& urlPath) const {
    if (urlPath == "/" || urlPath == "/index.html") {
        return staticRoot_ / "index.html";
    }
    std::string clean = urlPath;
    while (!clean.empty() && clean.front() == '/') {
        clean.erase(clean.begin());
    }
    fs::path candidate = fs::weakly_canonical(staticRoot_ / clean);
    fs::path staticCanon = fs::weakly_canonical(staticRoot_);
    auto cIt = candidate.begin();
    for (auto sIt = staticCanon.begin(); sIt != staticCanon.end(); ++sIt, ++cIt) {
        if (cIt == candidate.end() || *cIt != *sIt) {
            return staticRoot_ / "__not_found__";
        }
    }
    return candidate;
}

std::string HttpServer::mimeType(const fs::path& path) const {
    const std::string ext = lower(path.extension().string());
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".js") return "application/javascript; charset=utf-8";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".bmp") return "image/bmp";
    return "application/octet-stream";
}

void HttpServer::sendFile(int clientFd, const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    sendBytes(clientFd, 200, mimeType(path), bytes);
}

void HttpServer::sendJson(int clientFd, int status, const std::string& json) {
    sendText(clientFd, status, "application/json; charset=utf-8", json);
}

void HttpServer::sendText(int clientFd, int status, const std::string& contentType, const std::string& text) {
    sendBytes(clientFd, status, contentType, toBytes(text));
}

void HttpServer::sendError(int clientFd, int status, const std::string& message) {
    sendJson(clientFd, status, "{\"ok\":false,\"error\":\"" + jsonEscapeLocal(message) + "\"}");
}

void HttpServer::sendBytes(int clientFd, int status, const std::string& contentType, const std::vector<unsigned char>& bytes) {
    std::string reason = "OK";
    if (status == 202) reason = "Accepted";
    if (status == 204) reason = "No Content";
    if (status == 400) reason = "Bad Request";
    if (status == 404) reason = "Not Found";
    if (status == 500) reason = "Internal Server Error";

    std::ostringstream headers;
    headers << "HTTP/1.1 " << status << " " << reason << "\r\n";
    headers << "Content-Type: " << contentType << "\r\n";
    headers << "Content-Length: " << bytes.size() << "\r\n";
    headers << "Access-Control-Allow-Origin: *\r\n";
    headers << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    headers << "Access-Control-Allow-Headers: Content-Type\r\n";
    headers << "Connection: close\r\n\r\n";
    const std::string headerText = headers.str();
    ::send(clientFd, headerText.data(), headerText.size(), 0);
    if (!bytes.empty()) {
        ::send(clientFd, bytes.data(), bytes.size(), 0);
    }
}


void HttpServer::dispatchClient(int clientFd) {
    std::lock_guard<std::mutex> lock(workerMutex_);
    pendingClients_.push_back(clientFd);
    workerCv_.notify_one();
}

void HttpServer::workerLoop() {
    while (true) {
        int clientFd = -1;
        {
            std::unique_lock<std::mutex> lock(workerMutex_);
            workerCv_.wait(lock, [&]() { return stopWorkers_ || !pendingClients_.empty(); });
            if (stopWorkers_ && pendingClients_.empty()) {
                return;
            }
            clientFd = pendingClients_.front();
            pendingClients_.pop_front();
            ++activeWorkers_;
        }
        handleClient(clientFd);
        {
            std::lock_guard<std::mutex> lock(workerMutex_);
            --activeWorkers_;
        }
        workerCv_.notify_one();
    }
}

}  // namespace faceguard
