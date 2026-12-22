#pragma once

#include "json.h"

#include <map>
#include <stdexcept>
#include <string>

// Local inference only. Slot affinity is a scheduling hint, never an authority
// to cancel another task, restore a KV snapshot or continue without a prompt.
namespace p1_gateway {

using headers = std::map<std::string, std::string>;

inline std::string session(const headers & request) {
    const auto it = request.find("x-p1-session");
    if (it == request.end()) {
        return {};
    }
    const auto & tag = it->second;
    if (tag.empty() || tag.size() > 96 ||
            tag.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ._:-") != std::string::npos) {
        throw std::invalid_argument("Invalid x-p1-session");
    }
    return tag;
}

inline int slot(const common_json & data, int parallel, const std::string & tag) {
    for (const auto * key : {"n", "n_cmpl", "n_cache_reuse"}) {
        if (data.contains(key)) {
            const auto & value = data.at(key);
            const int expected = std::string(key) == "n_cache_reuse" ? 0 : 1;
            if (!value.is_number_integer() || value != expected) {
                throw std::invalid_argument("P1 requires n=1 and n_cache_reuse=0");
            }
        }
    }
    if (!data.contains("id_slot")) {
        return -1;
    }
    const auto & value = data.at("id_slot");
    // Check before narrowing to avoid wrapped indices selecting another slot.
    if (!value.is_number_integer() || value.get<double>() < -1 || value.get<double>() >= parallel) {
        throw std::invalid_argument("Invalid id_slot");
    }
    const int id = value.get<int>();
    if (id != -1 && !tag.empty()) {
        throw std::invalid_argument("Provide only one of id_slot and x-p1-session");
    }
    return id;
}

inline void validate_messages(const common_json & body) {
    const auto & messages = body.at("messages");
    if (!messages.is_array() || messages.empty()) {
        throw std::invalid_argument("Expected a nonempty messages array");
    }
    for (const auto & message : messages) {
        if (!message.is_object() || !message.at("role").is_string()) {
            throw std::invalid_argument("Expected a message with a role");
        }
    }
}

inline void validate_prompt(const common_json & prompt, int vocab_size) {
    // Validate numeric IDs before the tokenizer narrows them to llama_token.
    // A single prompt can also arrive as [prompt] or {"prompt_string": [...]}.
    const auto & input = prompt.is_array() && prompt.size() == 1 ? prompt.at(0) : prompt;
    const auto & data = input.is_object() ? input.at("prompt_string") : input.is_array() ? input : prompt;
    if (!data.is_array()) {
        return;
    }
    for (const auto & item : data) {
        if (!item.is_string() && (!item.is_number_integer() ||
                item.get<double>() < 0 || item.get<double>() >= vocab_size)) {
            throw std::invalid_argument("Invalid prompt token or multiple prompts");
        }
    }
}

// Run only on the scheduler thread. Recompute on admission after deferral.
// Busy sessions queue on their slot. Unseen sessions take the oldest idle
// slot, allowing an abandoned session to be reclaimed without a lease timer.
template<class Slots>
int select(const Slots & slots, const std::string & tag) {
    int id = -1;
    int64_t oldest = 0;
    for (const auto & slot : slots) {
        const auto & owner = slot.task ? slot.task : slot.task_prev;
        if (owner && owner->p1_session == tag) {
            return slot.id;
        }
        if (!slot.is_processing() && (id == -1 || slot.t_last_used < oldest)) {
            id = slot.id;
            oldest = slot.t_last_used;
        }
    }
    return id;
}

// Claude Code requests a text-only summary. Leave normal /v1/messages
// traffic untouched, including normal user prompts that mention compaction.
inline void compact(common_json & body, const headers & request) {
    const auto it = request.find("x-claude-code-compaction");
    if (it == request.end()) {
        return;
    }
    if (it->second != "auto" && it->second != "manual" && it->second != "reactive") {
        throw std::invalid_argument("Invalid compaction hint");
    }
    if (body.contains("extra_params") && (!body.at("extra_params").is_object() || !body.at("extra_params").empty())) {
        throw std::invalid_argument("Cannot override native compaction parameters");
    }
    for (const auto * key : {"output_config", "chat_template_kwargs"}) {
        if (body.contains(key) && !body.at(key).is_object()) {
            throw std::invalid_argument("Invalid compaction parameters");
        }
    }
    auto & turns = body.at("messages");
    if (!turns.is_array() || turns.empty() || turns.back().at("role") != "user") {
        throw std::invalid_argument("Expected a final user compaction instruction");
    }
    auto & blocks = turns.back().at("content");
    if (blocks.is_array()) {
        // The Anthropic converter otherwise emits text before tool results.
        // Keep the trailing SDK instruction last.
        size_t split = blocks.size();
        for (const auto & block : blocks) {
            if (!block.is_object()) {
                throw std::invalid_argument("Invalid compaction content block");
            }
        }
        while (split > 0 && blocks.at(split - 1).at("type") == "text") {
            --split;
        }
        if (split == blocks.size()) {
            throw std::invalid_argument("Missing compaction instruction");
        }
        if (split > 0 && blocks.at(split - 1).at("type") == "tool_result") {
            auto tail = common_json::array();
            for (size_t i = split; i < blocks.size(); ++i) {
                tail.push_back(blocks.at(i));
            }
            while (blocks.size() > split) {
                blocks.erase(blocks.size() - 1);
            }
            turns.push_back({{"role", "user"}, {"content", std::move(tail)}});
        }
    } else if (!blocks.is_string() || blocks.get<std::string>().empty()) {
        throw std::invalid_argument("Invalid compaction instruction");
    }
    turns.push_back({{"role", "assistant"}, {"content", "<analysis>\n\n</analysis>\n\n<summary>\n"}});
    for (const auto * key : {"tools", "tool_choice", "reasoning_effort"}) {
        body.erase(key);
    }
    body["extra_params"] = {{"echo", true}};
    body["thinking"] = {{"type", "disabled"}};
    body["output_config"]["effort"] = "off";
    body["chat_template_kwargs"]["enable_thinking"] = false;
    body["chat_template_kwargs"]["reasoning_effort"] = "off";
}

} // namespace p1_gateway
