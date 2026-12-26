#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <exception>
#include <limits>
#include <map>
#include <string>

#include <adios2.h>

// Effective BP5 (and related) engine options, used both for the memory
// estimate and to expose what the engine will actually do. Values are read
// from a config-declared IO after the checkpoint overrides are applied.
struct EngineOptions
{
	std::string engineType;
	bool asyncWrite = false;
	bool directIO = false;
	std::size_t bufferChunkSize = 128ULL * 1024 * 1024;	 // ADIOS2 DefaultBufferChunkSize
	std::size_t minDeferredSize = 4ULL * 1024 * 1024;	 // ADIOS2 DefaultMinDeferredSize
	std::size_t maxShmSize = 2ULL * 2147381248ULL;		 // ADIOS2 DefaultMaxShmSize (~4 GiB)
	std::string aggregationType = "TwoLevelShm";
	int numAggregators = 0;	 // 0 means "not set"
	int aggregatorRatio = 0;
	int numSubFiles = 0;

	// ADIOS2 parameter names and values are case-insensitive.
	[[nodiscard]] static std::string lowerCase(std::string value)
	{
		for (char& c : value) {
			c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		}
		return value;
	}

	// True when the engine name denotes a BP-based engine ("bp", "bp4", "bp5", ...).
	[[nodiscard]] static bool isBP(const std::string& engineName)
	{
		return lowerCase(engineName).rfind("bp", 0) == 0;
	}

	[[nodiscard]] bool isBP() const
	{
		return isBP(engineType);
	}

	// With AsyncWrite or DirectIO, BP5 copies every deferred Put into its own
	// buffers at EndStep (the application may overwrite the user buffers
	// before the background writer drains them), so the peak grows by roughly
	// one full payload.
	[[nodiscard]] bool copiesDeferredData() const
	{
		return isBP() && (asyncWrite || directIO);
	}

	// TwoLevelShm allocates one shared-memory segment (2 * largest
	// rank payload, capped by MaxShmSize) per node-local aggregator chain.
	[[nodiscard]] bool usesSharedMemoryAggregation() const
	{
		return isBP() && lowerCase(aggregationType) == "twolevelshm";
	}

	// Number of TwoLevelShm shared-memory segments allocated per node.
	// BP5 splits each node into one aggregator chain per node-local
	// aggregator; a chain with more than one rank allocates one segment,
	// while a node where every rank is an aggregator allocates none.
	[[nodiscard]] long long sharedMemorySegmentsPerNode(int ranksPerNode, int totalRanks) const
	{
		if (! usesSharedMemoryAggregation() || ranksPerNode <= 1 || totalRanks <= 0) {
			return 0;
		}
		const long long nodes = (static_cast<long long>(totalRanks) + ranksPerNode - 1) / ranksPerNode;
		long long aggregators = numAggregators;
		if (aggregators <= 0) {
			if (aggregatorRatio > 0) {
				aggregators = totalRanks / aggregatorRatio;
			}
			else if (numSubFiles > 0) {
				aggregators = numSubFiles;
			}
		}
		// BP5 clamps NumAggregators to [0, nproc]; 0 selects one per node.
		aggregators = std::min<long long>(aggregators, totalRanks);
		long long perNode = (aggregators > 0) ? aggregators / nodes : 1;
		perNode = std::max<long long>(perNode, 1);
		const long long ranks = ranksPerNode;
		perNode = std::min<long long>(perNode, ranks);
		// A homogeneous node splits into perNode chains of floor/ceil(ranks / perNode)
		// ranks; only chains with more than one rank allocate a segment.
		return std::min<long long>(perNode, ranks - perNode);
	}

	// Parse the ADIOS2 engine parameters of an IO. Keys are matched
	// case-insensitively with the same last-wins resolution BP5 applies when
	// it lowercases parameter names.
	[[nodiscard]] static EngineOptions fromIO(const adios2::IO& io)
	{
		EngineOptions options;
		options.engineType = io.EngineType();
		if (lowerCase(options.engineType) == "file") {
			// ADIOS2 resolves the default File engine to BP5 for writing.
			options.engineType = "BP5";
		}

		std::map<std::string, std::string> params;
		const adios2::Params rawParams = io.Parameters();
		for (const auto& entry : rawParams) {
			params[lowerCase(entry.first)] = entry.second;
		}
		auto find = [&params](const std::string& key) -> std::string
		{
			auto it = params.find(lowerCase(key));
			return it == params.end() ? std::string{} : it->second;
		};
		const bool hasAsyncWriteKey = params.find("asyncwrite") != params.end();
		auto findBool = [&find](const std::string& key, bool fallback)
		{
			const std::string value = lowerCase(find(key));
			if (value == "true" || value == "on" || value == "yes") {
				return true;
			}
			if (value == "false" || value == "off" || value == "no") {
				return false;
			}
			return fallback;
		};
		// BP5 treats guided/auto/naive as truthy AsyncWrite modes, not booleans.
		auto findAsyncWrite = [&find](const std::string& key)
		{
			const std::string value = lowerCase(find(key));
			return value == "true" || value == "on" || value == "guided" || value == "auto" || value == "naive";
		};
		auto findInt = [&find](const std::string& key, int fallback)
		{
			const std::string value = find(key);
			if (value.empty()) {
				return fallback;
			}
			try {
				return std::stoi(value);
			}
			catch (const std::exception&) {
				return fallback;
			}
		};

		options.asyncWrite = findAsyncWrite("AsyncWrite");
		options.directIO = findBool("DirectIO", options.directIO);
		options.bufferChunkSize = parseSize(find("BufferChunkSize"), options.bufferChunkSize);
		options.minDeferredSize = parseSize(find("MinDeferredSize"), options.minDeferredSize);
		options.maxShmSize = parseSize(find("MaxShmSize"), options.maxShmSize);
		const std::string aggregation = find("AggregationType");
		if (! aggregation.empty()) {
			options.aggregationType = aggregation;
		}
		options.numAggregators = findInt("NumAggregators", options.numAggregators);
		options.aggregatorRatio = findInt("AggregatorRatio", options.aggregatorRatio);
		options.numSubFiles = findInt("NumSubFiles", options.numSubFiles);
		if (! hasAsyncWriteKey && ! find("DataFileTransport").empty()) {
			options.asyncWrite = true;
		}
		return options;
	}

	// Parse an integer byte-size value such as "4GB" or "128MB" using the BP5
	// parameter syntax (units B, KB, MB, GB; 1024-based). Values above the
	// estimator's signed range are rejected.
	[[nodiscard]] static std::size_t parseSize(const std::string& input, std::size_t fallback)
	{
		std::string value = lowerCase(input);
		const auto isSpace = [](char c)
		{
			return std::isspace(static_cast<unsigned char>(c)) != 0;
		};
		std::size_t begin = 0;
		while (begin < value.size() && isSpace(value[begin])) {
			++begin;
		}
		std::size_t end = value.size();
		while (end > begin && isSpace(value[end - 1])) {
			--end;
		}
		value = value.substr(begin, end - begin);
		if (value.empty()) {
			return fallback;
		}
		std::size_t unitLength = 0;
		unsigned long long factor = 1;
		if (value.size() >= 2 && value.compare(value.size() - 2, 2, "gb") == 0) {
			unitLength = 2;
			factor = 1024ULL * 1024ULL * 1024ULL;
		}
		else if (value.size() >= 2 && value.compare(value.size() - 2, 2, "mb") == 0) {
			unitLength = 2;
			factor = 1024ULL * 1024ULL;
		}
		else if (value.size() >= 2 && value.compare(value.size() - 2, 2, "kb") == 0) {
			unitLength = 2;
			factor = 1024ULL;
		}
		else if (value.back() == 'b') {
			unitLength = 1;
		}
		std::string number = value.substr(0, value.size() - unitLength);
		begin = 0;
		while (begin < number.size() && isSpace(number[begin])) {
			++begin;
		}
		end = number.size();
		while (end > begin && isSpace(number[end - 1])) {
			--end;
		}
		number = number.substr(begin, end - begin);
		if (! number.empty() && number.front() == '+') {
			number.erase(0, 1);
		}
		if (number.empty()) {
			return fallback;
		}
		for (const char c : number) {
			if (c < '0' || c > '9') {
				return fallback;
			}
		}
		unsigned long long parsed = 0;
		try {
			parsed = std::stoull(number);
		}
		catch (const std::exception&) {
			return fallback;
		}
		const auto limit = static_cast<unsigned long long>(std::numeric_limits<long long>::max());
		if (parsed > limit / factor) {
			return fallback;
		}
		return static_cast<std::size_t>(parsed * factor);
	}
};
