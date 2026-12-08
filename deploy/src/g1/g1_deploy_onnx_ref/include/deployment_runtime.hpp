// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once

#include <ifaddrs.h>
#include <arpa/inet.h>
#include <net/if.h>
#include <string>

namespace deployment_runtime {

inline constexpr const char* kLegacyLogDirectory =
    "logs";

inline bool IsLoopbackInterface(const std::string& name) {
    ifaddrs* interfaces = nullptr;
    if (getifaddrs(&interfaces) != 0) {
        return false;  // Fail closed if the interface cannot be verified.
    }
    bool loopback = false;
    for (const auto* item = interfaces; item != nullptr; item = item->ifa_next) {
        if ((item->ifa_flags & IFF_LOOPBACK) == 0) {
            continue;
        }
        // The existing launcher also accepts numeric IP selectors. Accept
        // only addresses actually assigned to a verified loopback interface.
        char address[INET6_ADDRSTRLEN] = {};
        if (item->ifa_addr != nullptr) {
            if (item->ifa_addr->sa_family == AF_INET) {
                inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in*>(item->ifa_addr)->sin_addr,
                          address, sizeof(address));
            } else if (item->ifa_addr->sa_family == AF_INET6) {
                inet_ntop(AF_INET6, &reinterpret_cast<const sockaddr_in6*>(item->ifa_addr)->sin6_addr,
                          address, sizeof(address));
            }
        }
        if ((item->ifa_name != nullptr && name == item->ifa_name) ||
            (address[0] != '\0' && name == address)) {
            loopback = true;
            break;
        }
    }
    freeifaddrs(interfaces);
    return loopback;
}

// CRC is deliberately absent: skipping packet validation must never relax
// scheduling, velocity guards, or access to synchronous debug file writes.
inline std::string ValidateOptions(bool simulation, bool allow_non_realtime,
                                   bool loopback, bool debug_snapshot) {
    if (simulation && !loopback) {
        return "--simulation requires a verified loopback network interface or its assigned IP";
    }
    if (allow_non_realtime && !simulation) {
        return "--allow-non-realtime requires --simulation on a loopback interface";
    }
    if (debug_snapshot && !simulation) {
        return "--debug-snapshot-dir is simulation-only; use --simulation on a loopback interface";
    }
    return {};
}

}  // namespace deployment_runtime
