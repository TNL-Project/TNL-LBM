#pragma once

#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

//! Paths read from `/proc/self/cgroup`: unified (v2) and v1 memory-controller hierarchies.
struct CgroupPaths
{
	std::string v2;
	std::string v1Memory;
};

//! Mount point and mount root of one cgroup hierarchy mount from `/proc/self/mountinfo`.
struct CgroupMount
{
	std::string mountPoint;
	std::string mountRoot;
};

//! All cgroup2 mounts and all v1 mounts exposing the memory controller from `/proc/self/mountinfo`.
struct CgroupMounts
{
	std::vector<CgroupMount> v2;
	std::vector<CgroupMount> v1Memory;
};

//! Lexically normalize a path: resolve `.`/`..` and duplicate slashes; keep root `/`.
inline std::string normalizeCgroupPath(const std::string& path)
{
	if (path.empty()) {
		return {};
	}
	std::string result = std::filesystem::path(path).lexically_normal().generic_string();
	while (result.size() > 1 && result.back() == '/') {
		result.pop_back();
	}
	return result;
}

//! Decode octal escapes (`\040`, `\011`, `\012`, `\134`, ...) used in mountinfo fields.
inline std::string unescapeMountInfoPath(const std::string& path)
{
	std::string result;
	result.reserve(path.size());
	for (std::size_t i = 0; i < path.size(); ++i) {
		if (path[i] == '\\' && i + 3 < path.size() && path[i + 1] >= '0' && path[i + 1] <= '7' && path[i + 2] >= '0' && path[i + 2] <= '7'
			&& path[i + 3] >= '0' && path[i + 3] <= '7')
		{
			const int value = (path[i + 1] - '0') * 64 + (path[i + 2] - '0') * 8 + (path[i + 3] - '0');
			result.push_back(static_cast<char>(value));
			i += 3;
		}
		else {
			result.push_back(path[i]);
		}
	}
	return result;
}

//! Extract the unified (v2) and v1 memory-controller paths from `/proc/self/cgroup` content.
inline CgroupPaths parseCgroupFile(const std::string& content)
{
	CgroupPaths paths;
	std::istringstream stream(content);
	std::string line;
	while (std::getline(stream, line)) {
		const auto first = line.find(':');
		const auto second = (first == std::string::npos) ? std::string::npos : line.find(':', first + 1);
		if (first == std::string::npos || second == std::string::npos) {
			continue;
		}
		const std::string controllers = line.substr(first + 1, second - first - 1);
		const std::string path = line.substr(second + 1);
		if (controllers.empty()) {
			if (paths.v2.empty()) {
				paths.v2 = path;
			}
			continue;
		}
		std::size_t start = 0;
		while (start <= controllers.size()) {
			const auto comma = controllers.find(',', start);
			const auto token = controllers.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
			if (token == "memory") {
				if (paths.v1Memory.empty()) {
					paths.v1Memory = path;
				}
				break;
			}
			if (comma == std::string::npos) {
				break;
			}
			start = comma + 1;
		}
	}
	return paths;
}

//! Find all cgroup2 mounts and all v1 mounts exposing the memory controller in `/proc/self/mountinfo` content.
inline CgroupMounts parseCgroupMountInfo(const std::string& content)
{
	CgroupMounts mounts;
	std::istringstream stream(content);
	std::string line;
	while (std::getline(stream, line)) {
		std::istringstream fields(line);
		std::string token;
		std::string mountRoot;
		std::string mountPoint;
		for (int field = 1; field <= 5 && fields >> token; ++field) {
			if (field == 4) {
				mountRoot = token;
			}
			else if (field == 5) {
				mountPoint = token;
			}
		}
		if (mountRoot.empty() || mountPoint.empty()) {
			continue;
		}
		while (fields >> token && token != "-") {
		}
		std::string fsType;
		std::string fsSource;
		std::string superOptions;
		if (! (fields >> fsType >> fsSource >> superOptions)) {
			continue;
		}
		mountRoot = normalizeCgroupPath(unescapeMountInfoPath(mountRoot));
		mountPoint = normalizeCgroupPath(unescapeMountInfoPath(mountPoint));
		if (fsType == "cgroup2") {
			mounts.v2.push_back({mountPoint, mountRoot});
		}
		else if (fsType == "cgroup") {
			std::size_t start = 0;
			while (start <= superOptions.size()) {
				const auto comma = superOptions.find(',', start);
				const auto option = superOptions.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
				if (option == "memory") {
					mounts.v1Memory.push_back({mountPoint, mountRoot});
					break;
				}
				if (comma == std::string::npos) {
					break;
				}
				start = comma + 1;
			}
		}
	}
	return mounts;
}

/**
 * Map a cgroup path under a mount root to its path inside the mount point.
 * Returns an empty string when the cgroup path is outside the mount root.
 */
inline std::string joinCgroupPath(const std::string& mountPoint, const std::string& mountRoot, const std::string& cgroupPath)
{
	std::string point = normalizeCgroupPath(mountPoint);
	const std::string root = normalizeCgroupPath(mountRoot);
	const std::string path = normalizeCgroupPath(cgroupPath);
	if (point.empty() || point.front() != '/' || root.empty() || root.front() != '/' || path.empty() || path.front() != '/') {
		return {};
	}
	const std::filesystem::path relative = std::filesystem::path(path).lexically_relative(root);
	const std::string relativePath = relative.generic_string();
	if (relativePath == ".") {
		return point;
	}
	if (relativePath.empty() || relativePath == ".." || relativePath.rfind("../", 0) == 0) {
		return {};
	}
	return (point == "/") ? "/" + relativePath : point + "/" + relativePath;
}

//! Append `<cgroup>/<fileName>` candidates from `start` up the hierarchy to `mountPoint`, inclusive.
inline void
appendCgroupLimitFiles(const std::string& start, const std::string& mountPoint, const std::string& fileName, std::vector<std::string>& files)
{
	if (start.empty()) {
		return;
	}
	const std::string stop = normalizeCgroupPath(mountPoint);
	std::string current = normalizeCgroupPath(start);
	while (! current.empty()) {
		std::string file = current;
		if (file != "/") {
			file += '/';
		}
		file += fileName;
		files.push_back(file);
		if (current == stop || current == "/") {
			break;
		}
		const auto slash = current.find_last_of('/');
		if (slash == std::string::npos) {
			break;
		}
		current = (slash == 0) ? "/" : current.substr(0, slash);
	}
}

/**
 * Return memory-limit file candidates for the v2 and v1 memory-controller
 * mounts, ordered from the process cgroup up to each mount point.
 */
inline std::vector<std::string> cgroupMemoryLimitFiles(const std::string& cgroupContent, const std::string& mountInfoContent)
{
	const CgroupPaths paths = parseCgroupFile(cgroupContent);
	const CgroupMounts mounts = parseCgroupMountInfo(mountInfoContent);
	std::vector<std::string> files;
	if (! paths.v2.empty()) {
		for (const auto& mount : mounts.v2) {
			const std::string start = joinCgroupPath(mount.mountPoint, mount.mountRoot, paths.v2);
			appendCgroupLimitFiles(start, mount.mountPoint, "memory.max", files);
		}
	}
	if (! paths.v1Memory.empty()) {
		for (const auto& mount : mounts.v1Memory) {
			const std::string start = joinCgroupPath(mount.mountPoint, mount.mountRoot, paths.v1Memory);
			appendCgroupLimitFiles(start, mount.mountPoint, "memory.limit_in_bytes", files);
		}
	}
	return files;
}

//! Read a whole file, returning an empty string if it cannot be opened.
inline std::string readCgroupInfoFile(const std::string& path)
{
	std::ifstream file(path);
	if (! file) {
		return {};
	}
	std::ostringstream stream;
	stream << file.rdbuf();
	return stream.str();
}

//! Read a numeric memory limit from a cgroup file; returns 0 when missing, unlimited (`max`), or invalid.
inline long long readMemoryLimitFile(const std::string& path)
{
	std::ifstream file(path);
	if (! file) {
		return 0;
	}
	std::string value;
	if (! std::getline(file, value) || value.empty() || value == "max") {
		return 0;
	}
	try {
		const long long limit = std::stoll(value);
		if (limit > 0 && limit < (1LL << 60)) {
			return limit;
		}
	}
	catch (const std::exception&) {
	}
	return 0;
}

/**
 * Return the smallest finite memory limit found among the resolved cgroup
 * files, optionally falling back to the legacy `/sys/fs/cgroup` paths.
 */
inline long long readCgroupMemoryLimit(const std::string& cgroupContent, const std::string& mountInfoContent, bool includeLegacyRoots = false)
{
	long long best = 0;
	for (const auto& file : cgroupMemoryLimitFiles(cgroupContent, mountInfoContent)) {
		const long long limit = readMemoryLimitFile(file);
		if (limit > 0 && (best == 0 || limit < best)) {
			best = limit;
		}
	}
	if (best == 0 && includeLegacyRoots) {
		for (const char* path : {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {
			const long long limit = readMemoryLimitFile(path);
			if (limit > 0 && (best == 0 || limit < best)) {
				best = limit;
			}
		}
	}
	return best;
}

//! Resolve the current process cgroup from `/proc/self` and return its memory limit, or 0 if unknown.
inline long long readCgroupMemoryLimit()
{
	return readCgroupMemoryLimit(readCgroupInfoFile("/proc/self/cgroup"), readCgroupInfoFile("/proc/self/mountinfo"), true);
}
