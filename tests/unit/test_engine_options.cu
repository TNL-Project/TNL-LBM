/*
 * Unit tests for EngineOptions (include/lbm3d/EngineOptions.h) and the
 * DataManager checkpoint parameter overrides: parsing of the ADIOS2 IO
 * engine parameters, byte-size parsing, and the derived engine-accounting
 * predicates used by the State memory estimate.
 */

#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>

#include <doctest/doctest.h>

#include <adios2.h>

#include "lbm3d/DataManager.h"
#include "lbm3d/EngineOptions.h"

TEST_SUITE_BEGIN("engineoptions");

TEST_CASE("engine name detection is case-insensitive")
{
	CHECK(EngineOptions::isBP("BP5"));
	CHECK(EngineOptions::isBP("bp4"));
	CHECK(EngineOptions::isBP("bp"));
	CHECK(EngineOptions::isBP("BP"));
	CHECK_FALSE(EngineOptions::isBP("sst"));
	CHECK_FALSE(EngineOptions::isBP("plugin"));
	CHECK_FALSE(EngineOptions::isBP(""));
}

TEST_CASE("byte-size parsing matches BP5 syntax")
{
	constexpr std::size_t MiB = 1024ULL * 1024ULL;
	constexpr std::size_t GiB = 1024ULL * MiB;
	CHECK(EngineOptions::parseSize("512", 7) == 512);
	CHECK(EngineOptions::parseSize("1024 B", 7) == 1024);
	CHECK(EngineOptions::parseSize("64KB", 7) == 64 * 1024);
	CHECK(EngineOptions::parseSize("128MB", 7) == 128 * MiB);
	CHECK(EngineOptions::parseSize("2GB", 7) == 2 * GiB);
	CHECK(EngineOptions::parseSize("+1GB", 7) == GiB);
	CHECK(EngineOptions::parseSize("9223372036854775807", 7) == 9223372036854775807ULL);
	CHECK(EngineOptions::parseSize("", 7) == 7);
	CHECK(EngineOptions::parseSize("nope", 7) == 7);
	CHECK(EngineOptions::parseSize("12XB", 7) == 7);
	CHECK(EngineOptions::parseSize("-1GB", 7) == 7);
	CHECK(EngineOptions::parseSize("0.5GB", 7) == 7);
	CHECK(EngineOptions::parseSize("2GiB", 7) == 7);
	CHECK(EngineOptions::parseSize("128MiB", 7) == 7);
	CHECK(EngineOptions::parseSize("1TB", 7) == 7);
	CHECK(EngineOptions::parseSize("inf", 7) == 7);
	CHECK(EngineOptions::parseSize("nan", 7) == 7);
	CHECK(EngineOptions::parseSize("1e30GB", 7) == 7);
	CHECK(EngineOptions::parseSize("9223372036854775808", 7) == 7);
}

TEST_CASE("fromIO reads engine parameters case-insensitively")
{
	adios2::ADIOS adios;
	adios2::IO io = adios.DeclareIO("TestIO");
	io.SetEngine("BP5");
	io.SetParameter("asyncwrite", "Guided");
	io.SetParameter("directio", "ON");
	io.SetParameter("bufferchunksize", "64MB");
	io.SetParameter("mindeferredsize", "1MB");
	io.SetParameter("maxshmsize", "2GB");
	io.SetParameter("aggregationtype", "TwoLevelShm");
	io.SetParameter("numaggregators", "4");
	io.SetParameter("aggregatorratio", "2");
	io.SetParameter("numsubfiles", "3");

	const EngineOptions options = EngineOptions::fromIO(io);
	CHECK(options.engineType == "BP5");
	CHECK(options.isBP());
	CHECK(options.asyncWrite);
	CHECK(options.directIO);
	CHECK(options.bufferChunkSize == 64ULL * 1024 * 1024);
	CHECK(options.minDeferredSize == 1024ULL * 1024);
	CHECK(options.maxShmSize == 2ULL * 1024 * 1024 * 1024);
	CHECK(options.aggregationType == "TwoLevelShm");
	CHECK(options.numAggregators == 4);
	CHECK(options.aggregatorRatio == 2);
	CHECK(options.numSubFiles == 3);
	CHECK(options.copiesDeferredData());
	CHECK(options.usesSharedMemoryAggregation());
}

TEST_CASE("fromIO defaults and boolean syntax")
{
	adios2::ADIOS adios;
	adios2::IO io = adios.DeclareIO("DefaultsIO");
	io.SetEngine("BP5");
	io.SetParameter("AsyncWrite", "true");
	EngineOptions options = EngineOptions::fromIO(io);
	CHECK(options.asyncWrite);
	CHECK_FALSE(options.directIO);
	CHECK(options.bufferChunkSize == 128ULL * 1024 * 1024);
	CHECK(options.minDeferredSize == 4ULL * 1024 * 1024);
	CHECK(options.maxShmSize == 2ULL * 2147381248ULL);
	CHECK(options.aggregationType == "TwoLevelShm");
	CHECK(options.copiesDeferredData());
	CHECK(options.usesSharedMemoryAggregation());

	for (const char* value : {"true", "on", "guided", "auto", "naive", "TRUE", "Guided"}) {
		io.SetParameter("AsyncWrite", value);
		CHECK(EngineOptions::fromIO(io).asyncWrite);
	}
	for (const char* value : {"false", "off", "sync", "FALSE"}) {
		io.SetParameter("AsyncWrite", value);
		CHECK_FALSE(EngineOptions::fromIO(io).asyncWrite);
	}

	for (const char* value : {"true", "on", "yes", "TRUE", "Yes"}) {
		io.SetParameter("DirectIO", value);
		CHECK(EngineOptions::fromIO(io).directIO);
	}
	for (const char* value : {"false", "off", "no", "FALSE"}) {
		io.SetParameter("DirectIO", value);
		CHECK_FALSE(EngineOptions::fromIO(io).directIO);
	}
}

TEST_CASE("fromIO mirrors BP5 duplicate-key resolution")
{
	adios2::ADIOS adios;
	adios2::IO io = adios.DeclareIO("DuplicatesIO");
	io.SetEngine("BP5");
	io.SetParameter("AsyncWrite", "false");
	io.SetParameter("asyncwrite", "guided");
	CHECK(EngineOptions::fromIO(io).asyncWrite);
	io.SetParameter("asyncwrite", "off");
	CHECK_FALSE(EngineOptions::fromIO(io).asyncWrite);
}

TEST_CASE("checkpoint config drops case-variant forced parameters")
{
	const std::string configPath = "test_engine_options_config.xml";
	{
		std::ofstream file(configPath);
		REQUIRE(static_cast<bool>(file));
		file << R"(<?xml version="1.0"?>
<adios-config>
  <io name="CheckpointLower">
    <engine type="BP5">
      <parameter key="asyncwrite" value="true"/>
      <parameter key="DirectIO" value="TRUE"/>
      <parameter key="maxshmsize" value="3GB"/>
    </engine>
  </io>
  <io name="CheckpointCanonical">
    <engine type="BP5">
      <parameter key="AsyncWrite" value="true"/>
      <parameter key="directio" value="yes"/>
    </engine>
  </io>
</adios-config>
)";
	}
	{
		adios2::ADIOS adios(configPath);
		DataManager dataManager(&adios);
		const EngineOptions lower = dataManager.getEngineOptions("CheckpointLower");
		CHECK_FALSE(lower.asyncWrite);
		CHECK_FALSE(lower.directIO);
		CHECK(lower.maxShmSize == 3ULL * 1024 * 1024 * 1024);
		const EngineOptions canonical = dataManager.getEngineOptions("CheckpointCanonical");
		CHECK_FALSE(canonical.asyncWrite);
		CHECK_FALSE(canonical.directIO);
	}
	std::remove(configPath.c_str());
}

TEST_CASE("shared-memory segments account for node-local aggregators")
{
	EngineOptions options;
	options.engineType = "BP5";
	options.aggregationType = "TwoLevelShm";
	CHECK(options.sharedMemorySegmentsPerNode(4, 8) == 1);
	CHECK(options.sharedMemorySegmentsPerNode(1, 8) == 0);
	CHECK(options.sharedMemorySegmentsPerNode(4, 4) == 1);
	options.numAggregators = 1;
	CHECK(options.sharedMemorySegmentsPerNode(4, 8) == 1);
	options.numAggregators = 3;
	CHECK(options.sharedMemorySegmentsPerNode(4, 4) == 1);
	CHECK(options.sharedMemorySegmentsPerNode(5, 5) == 2);
	CHECK(options.sharedMemorySegmentsPerNode(7, 7) == 3);
	options.numAggregators = 8;
	CHECK(options.sharedMemorySegmentsPerNode(4, 8) == 0);
	options.numAggregators = 4;
	CHECK(options.sharedMemorySegmentsPerNode(4, 8) == 2);
	options.numAggregators = 0;
	options.aggregatorRatio = 2;
	CHECK(options.sharedMemorySegmentsPerNode(4, 8) == 2);
	options.aggregatorRatio = 0;
	options.numSubFiles = 4;
	CHECK(options.sharedMemorySegmentsPerNode(4, 8) == 2);
	options.numSubFiles = 0;
	options.aggregationType = "EveryoneWrites";
	CHECK(options.sharedMemorySegmentsPerNode(4, 8) == 0);
}

TEST_CASE("fromIO mirrors implicit BP5 async for object storage")
{
	adios2::ADIOS adios;
	adios2::IO io = adios.DeclareIO("TransportIO");
	io.SetEngine("BP5");
	io.SetParameter("DataFileTransport", "awssdk");
	auto options = EngineOptions::fromIO(io);
	CHECK(options.asyncWrite);
	io.SetParameter("AsyncWrite", "off");
	options = EngineOptions::fromIO(io);
	CHECK_FALSE(options.asyncWrite);
	io.SetParameter("AsyncWrite", "guided");
	options = EngineOptions::fromIO(io);
	CHECK(options.asyncWrite);

	adios2::IO plain = adios.DeclareIO("PlainIO");
	plain.SetEngine("BP5");
	CHECK_FALSE(EngineOptions::fromIO(plain).asyncWrite);
}

TEST_CASE("non-BP engines never copy or aggregate through BP5 buffers")
{
	adios2::ADIOS adios;
	adios2::IO io = adios.DeclareIO("SstIO");
	io.SetEngine("SST");
	io.SetParameter("AsyncWrite", "true");
	io.SetParameter("DirectIO", "true");
	io.SetParameter("AggregationType", "TwoLevelShm");

	const EngineOptions options = EngineOptions::fromIO(io);
	CHECK_FALSE(options.isBP());
	CHECK_FALSE(options.copiesDeferredData());
	CHECK_FALSE(options.usesSharedMemoryAggregation());
}

TEST_CASE("default File engine resolves to BP5 for estimation")
{
	adios2::ADIOS adios;
	adios2::IO io = adios.DeclareIO("FileEngineIO");
	io.SetEngine("File");
	const EngineOptions options = EngineOptions::fromIO(io);
	CHECK(options.engineType == "BP5");
	CHECK(options.isBP());
	CHECK(options.usesSharedMemoryAggregation());
}

TEST_SUITE_END();
