#include "protocol/Protocol.h"

#include <sstream>
#include <stdexcept>

namespace hex {

Request parseRequest(const std::string& line) {
    std::istringstream stream(line);
    std::string move, board, turn;
    Request request;
    if (!std::getline(stream, request.command, ';') || !std::getline(stream, move, ';') ||
        !std::getline(stream, board, ';') || !std::getline(stream, turn, ';')) {
        throw std::invalid_argument("message has too few fields");
    }
    if (request.command != "START" && request.command != "CHANGE" && request.command != "SWAP") {
        throw std::invalid_argument("unknown command");
    }
    request.board = Board::fromProtocol(board);
    request.turn = std::stoi(turn);
    // The opponent's last move, "x,y", if given and not a swap ("-1,-1")
    const std::size_t comma = move.find(',');
    if (comma != std::string::npos) {
        const int x = std::stoi(move.substr(0, comma)), y = std::stoi(move.substr(comma + 1));
        if (x >= 0 && x < kSize && y >= 0 && y < kSize && !request.board.isEmpty(x * kSize + y)) {
            request.board.setLastMove(x * kSize + y);
        }
    }
    return request;
}

std::string formatMove(int cell) {
    return std::to_string(cell / kSize) + "," + std::to_string(cell % kSize);
}

}  // namespace hex
