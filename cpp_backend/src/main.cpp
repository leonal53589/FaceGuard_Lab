#include <filesystem>
#include <iostream>
#include <string>

#include "faceguard/model.hpp"
#include "http_server.hpp"

namespace fs = std::filesystem;

namespace {

struct Args {
    std::string host = "127.0.0.1";
    int port = 7860;
    fs::path root = fs::current_path();
    bool train = false;
    bool evaluate = false;
    bool noServer = false;
};

Args parseArgs(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) {
            args.host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            args.port = std::stoi(argv[++i]);
        } else if (a == "--root" && i + 1 < argc) {
            args.root = fs::path(argv[++i]);
        } else if (a == "--train") {
            args.train = true;
        } else if (a == "--evaluate") {
            args.evaluate = true;
        } else if (a == "--no-server") {
            args.noServer = true;
        } else if (a == "--help" || a == "-h") {
            std::cout
                << "FaceGuard C++ backend\n"
                << "Usage: faceguard_cpp [--root PATH] [--host 127.0.0.1] [--port 7860]\n"
                << "                     [--train] [--evaluate] [--no-server]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + a);
        }
    }
    return args;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args = parseArgs(argc, argv);
        args.root = fs::weakly_canonical(args.root);
        faceguard::FaceGuardModel model(args.root);

        if (args.train) {
            std::cout << model.train() << "\n";
        } else {
            model.load();
        }

        if (args.evaluate) {
            faceguard::EvaluationResult result = model.evaluate();
            std::cout << model.evaluationJson(result) << "\n";
        }

        if (args.noServer) {
            return 0;
        }

        model.load();
        faceguard::HttpServer server(args.host, args.port, args.root, model);
        const int port = server.bindFirstAvailable(20);
        std::cout << "FaceGuard C++ backend running at http://" << args.host << ":" << port << "\n";
        std::cout << "Root: " << args.root << "\n";
        std::cout << "Press Ctrl+C to stop the server.\n";
        server.serveForever();
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
