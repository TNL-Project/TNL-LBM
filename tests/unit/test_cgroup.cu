/*
 * Unit tests for lbm_common/cgroup.h path parsing and memory-limit file
 * discovery: mountinfo escape decoding, dot-dot normalization, v1/v2
 * mount resolution, and hierarchical candidate walking.
 */

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "lbm_common/cgroup.h"

TEST_SUITE_BEGIN("cgroup");

TEST_CASE("path normalization resolves dots and duplicate slashes")
{
	CHECK(normalizeCgroupPath("/") == "/");
	CHECK(normalizeCgroupPath("/../../..") == "/");
	CHECK(normalizeCgroupPath("/a/./b/../c/") == "/a/c");
	CHECK(normalizeCgroupPath("/a//b") == "/a/b");
	CHECK(normalizeCgroupPath("relative/../path") == "path");
}

TEST_CASE("mountinfo escapes are decoded")
{
	CHECK(unescapeMountInfoPath("/sys/fs/cgroup/my\\040group") == "/sys/fs/cgroup/my group");
	CHECK(unescapeMountInfoPath("/a\\011b\\012c") == "/a\tb\nc");
	CHECK(unescapeMountInfoPath("/a\\134b") == "/a\\b");
}

TEST_CASE("cgroup file parser finds v2 and v1 memory paths")
{
	const std::string content = "12:cpuset:/other\n"
								"11:cpu,memory:/job/123\n"
								"0::/user.slice/job/123\n";
	const CgroupPaths paths = parseCgroupFile(content);
	CHECK(paths.v2 == "/user.slice/job/123");
	CHECK(paths.v1Memory == "/job/123");
}

TEST_CASE("mountinfo parser selects v2 and memory-controller v1 mounts")
{
	const std::string content = "845 509 0:28 /../../../.. /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime master:7 - cgroup2 cgroup2 rw,nsdelegate\n"
								"846 509 0:29 / /sys/fs/cgroup/cpu rw,relatime - cgroup cgroup rw,cpu\n"
								"847 509 0:30 / /sys/fs/cgroup/memory rw,relatime - cgroup cgroup rw,memory\n";
	const CgroupMounts mounts = parseCgroupMountInfo(content);
	REQUIRE(mounts.v2.size() == 1);
	CHECK(mounts.v2[0].mountPoint == "/sys/fs/cgroup");
	CHECK(mounts.v2[0].mountRoot == "/");
	REQUIRE(mounts.v1Memory.size() == 1);
	CHECK(mounts.v1Memory[0].mountPoint == "/sys/fs/cgroup/memory");
	CHECK(mounts.v1Memory[0].mountRoot == "/");
}

TEST_CASE("mountinfo escaped mount points are decoded and normalized")
{
	const std::string content = "900 1 0:30 / /sys/fs/cgroup/my\\040group/ rw - cgroup2 cgroup2 rw\n";
	const CgroupMounts mounts = parseCgroupMountInfo(content);
	REQUIRE(mounts.v2.size() == 1);
	CHECK(mounts.v2[0].mountPoint == "/sys/fs/cgroup/my group");
	CHECK(mounts.v2[0].mountRoot == "/");
}

TEST_CASE("cgroup path joining normalizes and rejects mismatches")
{
	CHECK(joinCgroupPath("/sys/fs/cgroup", "/../../../..", "/job/123") == "/sys/fs/cgroup/job/123");
	CHECK(joinCgroupPath("/sys/fs/cgroup/memory", "/", "/job/123") == "/sys/fs/cgroup/memory/job/123");
	CHECK(joinCgroupPath("/sys/fs/cgroup/memory", "/job", "/job/123") == "/sys/fs/cgroup/memory/123");
	CHECK(joinCgroupPath("/sys/fs/cgroup/memory", "/job", "/job") == "/sys/fs/cgroup/memory");
	CHECK(joinCgroupPath("/sys/fs/cgroup", "/job", "/other/123").empty());
	CHECK(joinCgroupPath("/sys/fs/cgroup", "/job", "/jobby/1").empty());
	CHECK(joinCgroupPath("/", "/", "/job/123") == "/job/123");
}

TEST_CASE("memory limit files walk from the process cgroup to the mount point")
{
	const std::string cgroupContent = "12:cpuset:/other\n"
									  "11:cpu,memory:/job/123\n"
									  "0::/user.slice/job/123\n";
	const std::string mountInfoContent = "845 509 0:28 /../../../.. /sys/fs/cgroup rw,relatime - cgroup2 cgroup2 rw,nsdelegate\n"
										 "846 509 0:29 / /sys/fs/cgroup/cpu rw,relatime - cgroup cgroup rw,cpu\n"
										 "847 509 0:30 / /sys/fs/cgroup/memory rw,relatime - cgroup cgroup rw,memory\n";
	const std::vector<std::string> expected = {
		"/sys/fs/cgroup/user.slice/job/123/memory.max",
		"/sys/fs/cgroup/user.slice/job/memory.max",
		"/sys/fs/cgroup/user.slice/memory.max",
		"/sys/fs/cgroup/memory.max",
		"/sys/fs/cgroup/memory/job/123/memory.limit_in_bytes",
		"/sys/fs/cgroup/memory/job/memory.limit_in_bytes",
		"/sys/fs/cgroup/memory/memory.limit_in_bytes",
	};
	CHECK(cgroupMemoryLimitFiles(cgroupContent, mountInfoContent) == expected);
}

TEST_CASE("mismatched mount root yields no candidates")
{
	const std::string cgroupContent = "0::/job/123\n";
	const std::string mountInfoContent = "845 509 0:28 /other /sys/fs/cgroup rw,relatime - cgroup2 cgroup2 rw,nsdelegate\n";
	CHECK(cgroupMemoryLimitFiles(cgroupContent, mountInfoContent).empty());
}

TEST_CASE("root-mounted v2 hierarchy includes the root limit file")
{
	const std::string cgroupContent = "0::/job\n";
	const std::string mountInfoContent = "1 0 0:1 / / rw - cgroup2 cgroup2 rw\n";
	const std::vector<std::string> expected = {"/job/memory.max", "/memory.max"};
	CHECK(cgroupMemoryLimitFiles(cgroupContent, mountInfoContent) == expected);
}

TEST_CASE("root-mounted v1 hierarchy includes the root limit file")
{
	const std::string cgroupContent = "1:memory:/job\n";
	const std::string mountInfoContent = "1 0 0:2 / / rw - cgroup cgroup rw,memory\n";
	const std::vector<std::string> expected = {"/job/memory.limit_in_bytes", "/memory.limit_in_bytes"};
	CHECK(cgroupMemoryLimitFiles(cgroupContent, mountInfoContent) == expected);
}

TEST_CASE("later matching v2 mount is used after a mismatched first mount")
{
	const std::string cgroupContent = "0::/job/123\n";
	const std::string mountInfoContent = "845 509 0:28 /other /sys/fs/cgroup/bad rw,relatime - cgroup2 cgroup2 rw,nsdelegate\n"
										 "846 509 0:29 / /sys/fs/cgroup rw,relatime - cgroup2 cgroup2 rw,nsdelegate\n";
	const std::vector<std::string> expected = {
		"/sys/fs/cgroup/job/123/memory.max",
		"/sys/fs/cgroup/job/memory.max",
		"/sys/fs/cgroup/memory.max",
	};
	CHECK(cgroupMemoryLimitFiles(cgroupContent, mountInfoContent) == expected);
}

TEST_CASE("later matching v1 memory mount is used after a mismatched first mount")
{
	const std::string cgroupContent = "11:cpu,memory:/job/123\n";
	const std::string mountInfoContent = "845 509 0:29 /other /sys/fs/cgroup/memory-bad rw,relatime - cgroup cgroup rw,memory\n"
										 "846 509 0:30 / /sys/fs/cgroup/memory rw,relatime - cgroup cgroup rw,memory\n";
	const std::vector<std::string> expected = {
		"/sys/fs/cgroup/memory/job/123/memory.limit_in_bytes",
		"/sys/fs/cgroup/memory/job/memory.limit_in_bytes",
		"/sys/fs/cgroup/memory/memory.limit_in_bytes",
	};
	CHECK(cgroupMemoryLimitFiles(cgroupContent, mountInfoContent) == expected);
}

TEST_CASE("readMemoryLimitFile handles numeric, max, missing and invalid values")
{
	const std::string path = "test_cgroup_limit.tmp";
	{
		std::ofstream file(path);
		file << "1048576\n";
	}
	CHECK(readMemoryLimitFile(path) == 1048576);
	{
		std::ofstream file(path);
		file << "max\n";
	}
	CHECK(readMemoryLimitFile(path) == 0);
	{
		std::ofstream file(path);
		file << "abc\n";
	}
	CHECK(readMemoryLimitFile(path) == 0);
	{
		std::ofstream file(path);
		file << "-5\n";
	}
	CHECK(readMemoryLimitFile(path) == 0);
	std::remove(path.c_str());
	CHECK(readMemoryLimitFile(path) == 0);
}

TEST_CASE("readCgroupMemoryLimit returns zero when no candidates exist")
{
	CHECK(readCgroupMemoryLimit("", "", false) == 0);
}

TEST_SUITE_END();
