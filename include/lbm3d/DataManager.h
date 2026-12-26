#pragma once

#include <any>
#include <cstddef>
#include <string>
#include <map>
#include <vector>
#include <adios2.h>
#include <stdexcept>
#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <magic_enum/magic_enum.hpp>

#include "EngineOptions.h"

class DataManager
{
public:
	DataManager(adios2::ADIOS* adios)
	: adios(adios)
	{
		defaultIO = adios->DeclareIO("Output");
	}

	[[nodiscard]] bool isPluginEngine() const
	{
		return defaultIO.EngineType() == "plugin";
	}

	void setPluginDataModelPath(std::string path)
	{
		pluginDataModelPath_ = std::move(path);
	}

	[[nodiscard]] const std::string& getPluginDataModelPath() const
	{
		return pluginDataModelPath_;
	}

	// Prepare IO object without opening engine.
	// An empty configIOName creates a dynamic IO (named IO_<ioName>)
	// that inherits the default engine/params when not config-declared.
	// A non-empty configIOName reuses one fixed IO object of that name (e.g. "Checkpoint"),
	// takes its parameters only from that <io> block (or ADIOS2 defaults),
	// and enforces the checkpoint invariants:
	// a BP-based (restartable) engine written synchronously.
	void prepareIO(const std::string& ioName, const std::string& configIOName = "")
	{
		if (ios_.find(ioName) != ios_.end()) {
			return;	 // Already prepared
		}
		if (configIOName.empty()) {
			ios_.emplace(ioName, makeIO(ioName));
		}
		else {
			auto it = config_ios_.find(configIOName);
			if (it == config_ios_.end()) {
				it = config_ios_.emplace(configIOName, makeFixedIO(configIOName)).first;
			}
			ios_.emplace(ioName, it->second);
		}
		spdlog::info("Prepared IO for '{}' (variables can be defined now)", ioName);
	}

	EngineOptions getEngineOptions(const std::string& configIOName = "")
	{
		adios2::IO* io = nullptr;
		if (configIOName.empty()) {
			io = &defaultIO;
		}
		else {
			auto it = config_ios_.find(configIOName);
			if (it == config_ios_.end()) {
				it = config_ios_.emplace(configIOName, makeFixedIO(configIOName)).first;
			}
			io = &it->second;
		}
		return EngineOptions::fromIO(*io);
	}

	// Open engine after variables are defined
	// NOTE: this is an MPI collective function
	void openEngine(const std::string& ioName, adios2::Mode mode = adios2::Mode::Write)
	{
		auto io_it = ios_.find(ioName);
		if (io_it == ios_.end()) {
			prepareIO(ioName);
			io_it = ios_.find(ioName);
		}

		adios2::IO& io_ref = io_it->second;
		const bool is_bp_engine = EngineOptions::isBP(io_ref.EngineType());

		if (! is_bp_engine && mode == adios2::Mode::Append) {
			mode = adios2::Mode::Write;
		}

		// Check if engine already exists and is open
		auto eng_it = engines_.find(ioName);
		if (eng_it != engines_.end() && eng_it->second) {
			if (current_mode_[ioName] == mode) {
				return;
			}
			eng_it->second.Close();
			engines_.erase(ioName);
		}

		std::string filename = ioName;
		if (is_bp_engine) {
			filename += ".bp";
		}

		engines_[ioName] = io_ref.Open(filename, mode);
		current_mode_[ioName] = mode;
	}

	// NOTE: this is an MPI collective function
	void initEngine(const std::string& ioName, adios2::Mode mode = adios2::Mode::Write, const std::string& configIOName = "")
	{
		prepareIO(ioName, configIOName);
		openEngine(ioName, mode);
	}

	//this function is not necessary right now
	void ChangeEnginesToAppend()
	{
		for (auto& [ioName, engine] : engines_) {
			if (engine && current_mode_[ioName] == adios2::Mode::Write) {
				initEngine(ioName, adios2::Mode::Append);
			}
		}
	}

	[[nodiscard]] bool isEngineOpen(const std::string& ioName) const
	{
		return engines_.count(ioName) > 0 && engines_.at(ioName);
	}

	template <typename T>
	std::vector<T>& newStepBuffer(std::size_t reserve = 0)
	{
		std::any& any_buffer = stepBuffers_.emplace_back(std::make_any<std::vector<T>>());
		auto& buffer = std::any_cast<std::vector<T>&>(any_buffer);
		if (reserve > 0)
			buffer.reserve(reserve);
		return buffer;
	}

	void holdStepBuffer(std::any buffer)
	{
		stepBuffers_.push_back(std::move(buffer));
	}

	adios2::Engine& getEngine(const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}
		return engines_[ioName];
	}

	adios2::Mode getEngineMode(const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}
		return current_mode_[ioName];
	}

	// Explicitly close a specific engine
	// NOTE: this is an MPI collective function
	void closeEngine(const std::string& ioName)
	{
		if (isEngineOpen(ioName)) {
			engines_[ioName].Close();
			engines_.erase(ioName);
			spdlog::debug("Closed engine for {}", ioName);
		}
	}

	// Close all engines
	// NOTE: this is an MPI collective function
	void closeAllEngines()
	{
		while (! engines_.empty()) {
			closeEngine(engines_.begin()->first);
		}
		engines_.clear();
	}

	~DataManager()
	{
		closeAllEngines();
	}

	DataManager(const DataManager&) = delete;
	DataManager& operator=(const DataManager&) = delete;

	DataManager(DataManager&&) noexcept = default;
	DataManager& operator=(DataManager&&) noexcept = default;

	template <typename T>
	void
	defineData(const std::string& name, const adios2::Dims& shape, const adios2::Dims& start, const adios2::Dims& count, const std::string& ioName)
	{
		// Check if variable already exists in IO object
		auto var = ios_[ioName].InquireVariable<T>(name);

		if (! var) {
			// If not, define a new variable
			var = ios_[ioName].DefineVariable<T>(name, shape, start, count);
			spdlog::debug("Defined new variable {}", name);
		}
		else {
			// If it exists, update the shape, start, and count
			var.SetShape(shape);
			var.SetSelection({start, count});
			spdlog::debug("Reusing existing variable {}", name);
		}
	}

	template <typename T>
	void defineData(const std::string& name, const std::string& ioName)
	{
		// Check if variable already exists in IO object
		auto var = ios_[ioName].InquireVariable<T>(name);

		if (! var) {
			// If not, define a new variable
			var = ios_[ioName].DefineVariable<T>(name);
			spdlog::debug("Defined new variable {}", name);
		}
	}

	template <typename T>
	void defineAttribute(const std::string& name, const T& data, const std::string& ioName)
	{
		// Allow modification of attributes
		ios_[ioName].DefineAttribute<T>(name, data, "", "/", true);
	}

	template <typename T>
	void defineAttribute(const std::string& name, const T* data, size_t size, const std::string& ioName)
	{
		// Allow modification of attributes
		ios_[ioName].DefineAttribute<T>(name, data, size, "", "/", true);
	}

	template <typename T>
	void outputData(const std::string& varName, const T& data, const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}

		if (current_mode_[ioName] != adios2::Mode::Write && current_mode_[ioName] != adios2::Mode::Append) {
			throw std::runtime_error("Engine not in write mode");
		}

		adios2::Variable<T> var = ios_[ioName].InquireVariable<T>(varName);
		if (var) {
			engines_[ioName].Put(var, data);
			// engines_[ioName].PerformPuts();
		}
		else {
			throw std::runtime_error(fmt::format("Variable '{}' not found", varName));
		}
	}

	template <typename T>
	void outputData(const std::string& varName, const T* data, const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}

		if (current_mode_[ioName] != adios2::Mode::Write && current_mode_[ioName] != adios2::Mode::Append) {
			throw std::runtime_error("Engine not in write mode");
		}

		adios2::Variable<T> var = ios_[ioName].InquireVariable<T>(varName);
		if (var) {
			engines_[ioName].Put(var, data);
			// engines_[ioName].PerformPuts();
		}
		else {
			throw std::runtime_error(fmt::format("Variable '{}' not found", varName));
		}
	}

	// Methods for reading
	template <typename T>
	T readAttribute(const std::string& attrName, const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}

		if (current_mode_[ioName] != adios2::Mode::Read) {
			throw std::runtime_error("Engine not in read mode");
		}

		auto attr = ios_[ioName].InquireAttribute<T>(attrName);
		if (! attr) {
			throw std::runtime_error(fmt::format("Attribute '{}' not found", attrName));
		}

		return attr.Data()[0];
	}

	template <typename T>
	std::vector<T> readAttributeArray(const std::string& attrName, const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}

		if (current_mode_[ioName] != adios2::Mode::Read) {
			throw std::runtime_error("Engine not in read mode");
		}

		auto attr = ios_[ioName].InquireAttribute<T>(attrName);
		if (! attr) {
			throw std::runtime_error(fmt::format("Attribute '{}' not found", attrName));
		}

		return std::vector<T>(attr.Data(), attr.Data() + attr.Size());
	}

	template <typename T>
	void readVariable(const std::string& varName, T* data, const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}

		if (current_mode_[ioName] != adios2::Mode::Read) {
			throw std::runtime_error("Engine not in read mode");
		}

		adios2::Variable<T> var = ios_.at(ioName).InquireVariable<T>(varName);
		if (! var) {
			throw std::runtime_error(fmt::format("Variable '{}' not found", varName));
		}

		engines_[ioName].Get(var, data);
		engines_[ioName].PerformGets();
	}

	// NOTE: this is an MPI collective function
	void beginStep(const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}
		engines_[ioName].BeginStep();
	}

	void performPuts(const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}

		engines_[ioName].PerformPuts();
	}

	void performGets(const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}

		engines_[ioName].PerformGets();
	}

	// NOTE: this is an MPI collective function
	void endStep(const std::string& ioName)
	{
		if (! isEngineOpen(ioName)) {
			throw std::runtime_error(fmt::format("Engine for '{}' is not initialized", ioName));
		}
		engines_[ioName].EndStep();
		stepBuffers_.clear();
	}

	template <typename T>
	bool isVariableDefined(const std::string& varName, const std::string& ioName)
	{
		adios2::Variable<T> var = ios_.at(ioName).InquireVariable<T>(varName);
		return static_cast<bool>(var);
	}

	template <typename T>
	adios2::Variable<T> getVariable(const std::string& varName, const std::string& ioName)
	{
		adios2::Variable<T> var = ios_.at(ioName).InquireVariable<T>(varName);
		if (! var) {
			throw std::runtime_error(fmt::format("Variable '{}' not found", varName));
		}
		return var;
	}

private:
	adios2::IO makeIO(const std::string& ioName)
	{
		adios2::IO io_handle = adios->DeclareIO(fmt::format("IO_{}", ioName));
		if (! io_handle.InConfigFile()) {
			io_handle.SetEngine(defaultIO.EngineType());
			auto params = defaultIO.Parameters();
			if (defaultIO.EngineType() == "plugin" && ! pluginDataModelPath_.empty()) {
				params["DataModel"] = pluginDataModelPath_;
			}
			io_handle.SetParameters(params);
		}
		return io_handle;
	}

	adios2::IO makeFixedIO(const std::string& configIOName)
	{
		adios2::IO io_handle = adios->DeclareIO(configIOName);
		if (! io_handle.InConfigFile()) {
			// Independent of the default "Output" block: ADIOS2 defaults + BP.
			io_handle.SetEngine("BP5");
		}
		// A checkpoint must be a restartable BP file written synchronously.
		if (! EngineOptions::isBP(io_handle.EngineType())) {
			io_handle.SetEngine("BP5");
		}
		// BP5 lowercases parameter keys when it parses them. Drop any case
		// variant of the parameters forced below so a user value cannot win
		// over the forced setting during that normalization.
		bool hasCaseVariant = false;
		for (const auto& entry : io_handle.Parameters()) {
			const std::string lower = EngineOptions::lowerCase(entry.first);
			if ((lower == "asyncwrite" && entry.first != "AsyncWrite") || (lower == "directio" && entry.first != "DirectIO")) {
				hasCaseVariant = true;
				break;
			}
		}
		if (hasCaseVariant) {
			adios2::Params kept;
			for (const auto& entry : io_handle.Parameters()) {
				const std::string lower = EngineOptions::lowerCase(entry.first);
				if (lower != "asyncwrite" && lower != "directio") {
					kept[entry.first] = entry.second;
				}
			}
			io_handle.ClearParameters();
			io_handle.SetParameters(kept);
		}
		io_handle.SetParameter("AsyncWrite", "false");
		io_handle.SetParameter("DirectIO", "false");
		return io_handle;
	}

	adios2::ADIOS* adios;
	std::map<std::string, adios2::IO> ios_;
	std::map<std::string, adios2::IO> config_ios_;
	adios2::IO defaultIO;
	std::map<std::string, adios2::Engine> engines_;
	std::map<std::string, adios2::Mode> current_mode_;	// Track if in read or write mode
	std::string pluginDataModelPath_;
	std::vector<std::any> stepBuffers_;
};
