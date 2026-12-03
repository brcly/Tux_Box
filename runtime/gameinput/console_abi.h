// The GameInput v0 surface TuxBox serves, declared here so the provider and its guests build
// from the repository alone.
//
// GameInputDeviceInfo is the record a title allocates and the provider fills in. infoSize is
// sizeof of that record, so a title copies infoSize bytes into its own object: every field has to
// stay where the title expects it, and the record has to stay the same size. The observed layout
// is 320 bytes with the offsets asserted below. The interface tables are pinned by slot too, down
// to the offset of each method the provider implements, because a title calls the table by index.
#pragma once
#define NOMINMAX
#include <windows.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Bit sets a title combines before it asks for input.
#define CONSOLE_ABI_FLAGS(type)                                                                    \
    constexpr type operator|(type a, type b) { return type(uint32_t(a) | uint32_t(b)); }           \
    constexpr type operator&(type a, type b) { return type(uint32_t(a) & uint32_t(b)); }           \
    inline type& operator|=(type& a, type b) { return a = a | b; }

enum GameInputKind : uint32_t {
    GameInputKindUnknown = 0x00000000,
    GameInputKindRawDeviceReport = 0x00000001,
    GameInputKindControllerAxis = 0x00000002,
    GameInputKindControllerButton = 0x00000004,
    GameInputKindControllerSwitch = 0x00000008,
    GameInputKindController = 0x0000000E,
    GameInputKindKeyboard = 0x00000010,
    GameInputKindMouse = 0x00000020,
    GameInputKindTouch = 0x00000100,
    GameInputKindMotion = 0x00001000,
    GameInputKindArcadeStick = 0x00010000,
    GameInputKindFlightStick = 0x00020000,
    GameInputKindGamepad = 0x00040000,
    GameInputKindRacingWheel = 0x00080000,
    GameInputKindUiNavigation = 0x01000000
};
CONSOLE_ABI_FLAGS(GameInputKind)

enum GameInputDeviceStatus : uint32_t {
    GameInputDeviceNoStatus = 0x00000000,
    GameInputDeviceConnected = 0x00000001,
    GameInputDeviceInputEnabled = 0x00000002,
    GameInputDeviceOutputEnabled = 0x00000004,
    GameInputDeviceRawIoEnabled = 0x00000008,
    GameInputDeviceAudioCapture = 0x00000010,
    GameInputDeviceAudioRender = 0x00000020,
    GameInputDeviceSynchronized = 0x00000040,
    GameInputDeviceWireless = 0x00000080,
    GameInputDeviceUserIdle = 0x00100000,
    GameInputDeviceAnyStatus = 0x00FFFFFF
};
CONSOLE_ABI_FLAGS(GameInputDeviceStatus)

// How much of the existing devices a registration reports.
enum GameInputEnumerationKind : uint32_t {
    GameInputNoEnumeration = 0,
    GameInputAsyncEnumeration = 1,
    GameInputBlockingEnumeration = 2
};

enum GameInputFocusPolicy : uint32_t {
    GameInputDefaultFocusPolicy = 0x00000000,
    GameInputDisableBackgroundInput = 0x00000001,
    GameInputExclusiveForegroundInput = 0x00000002
};
CONSOLE_ABI_FLAGS(GameInputFocusPolicy)

enum GameInputSwitchPosition : int32_t {
    GameInputSwitchCenter = 0,
    GameInputSwitchUp = 1,
    GameInputSwitchUpRight = 2,
    GameInputSwitchRight = 3,
    GameInputSwitchDownRight = 4,
    GameInputSwitchDown = 5,
    GameInputSwitchDownLeft = 6,
    GameInputSwitchLeft = 7,
    GameInputSwitchUpLeft = 8
};

enum GameInputKeyboardKind : int32_t {
    GameInputUnknownKeyboard = -1,
    GameInputAnsiKeyboard = 0,
    GameInputIsoKeyboard = 1,
    GameInputKsKeyboard = 2,
    GameInputAbntKeyboard = 3,
    GameInputJisKeyboard = 4
};

enum GameInputMouseButtons : uint32_t {
    GameInputMouseNone = 0x00000000,
    GameInputMouseLeftButton = 0x00000001,
    GameInputMouseRightButton = 0x00000002,
    GameInputMouseMiddleButton = 0x00000004,
    GameInputMouseButton4 = 0x00000008,
    GameInputMouseButton5 = 0x00000010,
    GameInputMouseWheelTiltLeft = 0x00000020,
    GameInputMouseWheelTiltRight = 0x00000040
};
CONSOLE_ABI_FLAGS(GameInputMouseButtons)

enum GameInputGamepadButtons : uint32_t {
    GameInputGamepadNone = 0x00000000,
    GameInputGamepadMenu = 0x00000001,
    GameInputGamepadView = 0x00000002,
    GameInputGamepadA = 0x00000004,
    GameInputGamepadB = 0x00000008,
    GameInputGamepadX = 0x00000010,
    GameInputGamepadY = 0x00000020,
    GameInputGamepadDPadUp = 0x00000040,
    GameInputGamepadDPadDown = 0x00000080,
    GameInputGamepadDPadLeft = 0x00000100,
    GameInputGamepadDPadRight = 0x00000200,
    GameInputGamepadLeftShoulder = 0x00000400,
    GameInputGamepadRightShoulder = 0x00000800,
    GameInputGamepadLeftThumbstick = 0x00001000,
    GameInputGamepadRightThumbstick = 0x00002000
};
CONSOLE_ABI_FLAGS(GameInputGamepadButtons)

enum GameInputBatteryStatus : int32_t {
    GameInputBatteryUnknown = -1,
    GameInputBatteryNotPresent = 0,
    GameInputBatteryDischarging = 1,
    GameInputBatteryIdle = 2,
    GameInputBatteryCharging = 3
};

enum GameInputDeviceFamily : int32_t {
    GameInputFamilyVirtual = -1,
    GameInputFamilyAggregate = 0,
    GameInputFamilyXboxOne = 1,
    GameInputFamilyXbox360 = 2,
    GameInputFamilyHid = 3,
    GameInputFamilyI8042 = 4
};

enum GameInputDeviceCapabilities : uint32_t {
    GameInputDeviceCapabilityNone = 0x00000000,
    GameInputDeviceCapabilityAudio = 0x00000001,
    GameInputDeviceCapabilityPluginModule = 0x00000002,
    GameInputDeviceCapabilityPowerOff = 0x00000004,
    GameInputDeviceCapabilitySynchronization = 0x00000008,
    GameInputDeviceCapabilityWireless = 0x00000010
};
CONSOLE_ABI_FLAGS(GameInputDeviceCapabilities)

enum GameInputRawDeviceReportKind : uint32_t {
    GameInputRawInputReport = 0,
    GameInputRawOutputReport = 1,
    GameInputRawFeatureReport = 2
};

enum GameInputRumbleMotors : uint32_t {
    GameInputRumbleNone = 0x00000000,
    GameInputRumbleLowFrequency = 0x00000001,
    GameInputRumbleHighFrequency = 0x00000002,
    GameInputRumbleLeftTrigger = 0x00000004,
    GameInputRumbleRightTrigger = 0x00000008
};
CONSOLE_ABI_FLAGS(GameInputRumbleMotors)

// The labels the provider reports for a gamepad. The interface names more of them for inputs
// TuxBox does not serve, and a title only reads the ones filled in here.
enum GameInputLabel : int32_t {
    GameInputLabelUnknown = -1,
    GameInputLabelXboxMenu = 4,
    GameInputLabelXboxView = 5,
    GameInputLabelXboxA = 7,
    GameInputLabelXboxB = 8,
    GameInputLabelXboxX = 9,
    GameInputLabelXboxY = 10,
    GameInputLabelXboxDPadUp = 11,
    GameInputLabelXboxDPadDown = 12,
    GameInputLabelXboxDPadLeft = 13,
    GameInputLabelXboxDPadRight = 14,
    GameInputLabelXboxLeftShoulder = 15,
    GameInputLabelXboxLeftStickButton = 17,
    GameInputLabelXboxRightShoulder = 18,
    GameInputLabelXboxRightStickButton = 20
};

using GameInputCallbackToken = uint64_t;

// Registration callbacks carry the token they were registered with; time is the provider's
// microsecond clock.
using GameInputReadingCallback = void (CALLBACK*)(GameInputCallbackToken, void*, struct IGameInputReading*,
                                                 bool overrun);
using GameInputDeviceCallback = void (CALLBACK*)(GameInputCallbackToken, void*, struct IGameInputDevice*,
                                                uint64_t time, GameInputDeviceStatus current,
                                                GameInputDeviceStatus previous);
using GameInputGuideButtonCallback = void (CALLBACK*)(GameInputCallbackToken, void*, struct IGameInputDevice*,
                                                     uint64_t time, bool pressed);
using GameInputKeyboardLayoutCallback = void (CALLBACK*)(GameInputCallbackToken, void*,
                                                        struct IGameInputDevice*, uint64_t time,
                                                        uint32_t current, uint32_t previous);

struct GameInputUsage { uint16_t page, id; };
struct GameInputVersion { uint16_t major, minor, build, revision; };
struct GameInputString {
    uint32_t sizeInBytes;
    uint32_t codePointCount;
    char const* data;
};
static_assert(sizeof(GameInputUsage) == 4 && sizeof(GameInputVersion) == 8 && sizeof(GameInputString) == 16);

struct GameInputKeyState {
    uint32_t scanCode;
    uint32_t codePoint;
    uint8_t virtualKey;
    bool isDeadKey;
};
static_assert(sizeof(GameInputKeyState) == 12 && offsetof(GameInputKeyState, codePoint) == 4 &&
              offsetof(GameInputKeyState, virtualKey) == 8 && offsetof(GameInputKeyState, isDeadKey) == 9);

struct GameInputMouseState {
    GameInputMouseButtons buttons;
    int64_t positionX, positionY;
    int64_t wheelX, wheelY;
};
static_assert(sizeof(GameInputMouseState) == 40 && offsetof(GameInputMouseState, positionX) == 8 &&
              offsetof(GameInputMouseState, wheelY) == 32);

struct GameInputGamepadState {
    GameInputGamepadButtons buttons;
    float leftTrigger, rightTrigger;
    float leftThumbstickX, leftThumbstickY;
    float rightThumbstickX, rightThumbstickY;
};
static_assert(sizeof(GameInputGamepadState) == 28 && offsetof(GameInputGamepadState, leftTrigger) == 4 &&
              offsetof(GameInputGamepadState, rightThumbstickY) == 24);

struct GameInputBatteryState {
    float chargeRate, maxChargeRate, remainingCapacity, fullChargeCapacity;
    GameInputBatteryStatus status;
};
static_assert(sizeof(GameInputBatteryState) == 20 && offsetof(GameInputBatteryState, status) == 16);

struct GameInputRumbleParams { float lowFrequency, highFrequency, leftTrigger, rightTrigger; };
static_assert(sizeof(GameInputRumbleParams) == 16);

struct GameInputKeyboardInfo {
    GameInputKeyboardKind kind;
    uint32_t layout, keyCount, functionKeyCount, maxSimultaneousKeys, platformType, platformSubtype;
    GameInputString const* nativeLanguage;
};
static_assert(sizeof(GameInputKeyboardInfo) == 40 && offsetof(GameInputKeyboardInfo, maxSimultaneousKeys) == 16 &&
              offsetof(GameInputKeyboardInfo, nativeLanguage) == 32);

struct GameInputMouseInfo {
    GameInputMouseButtons supportedButtons;
    uint32_t sampleRate, sensorDpi;
    bool hasWheelX, hasWheelY;
};
static_assert(sizeof(GameInputMouseInfo) == 16 && offsetof(GameInputMouseInfo, sampleRate) == 4);

struct GameInputGamepadInfo {
    GameInputLabel menuButtonLabel, viewButtonLabel, aButtonLabel, bButtonLabel, xButtonLabel, yButtonLabel;
    GameInputLabel dpadUpLabel, dpadDownLabel, dpadLeftLabel, dpadRightLabel;
    GameInputLabel leftShoulderButtonLabel, rightShoulderButtonLabel;
    GameInputLabel leftThumbstickButtonLabel, rightThumbstickButtonLabel;
};
static_assert(sizeof(GameInputGamepadInfo) == 56 && offsetof(GameInputGamepadInfo, aButtonLabel) == 8 &&
              offsetof(GameInputGamepadInfo, rightThumbstickButtonLabel) == 52);

// Filled in by the provider for the devices it serves. Only the pointers can be null.
struct GameInputRawDeviceReportInfo;
struct GameInputControllerAxisInfo;
struct GameInputControllerButtonInfo;
struct GameInputControllerSwitchInfo;
struct GameInputTouchSensorInfo;
struct GameInputMotionInfo;
struct GameInputArcadeStickInfo;
struct GameInputFlightStickInfo;
struct GameInputRacingWheelInfo;
struct GameInputUiNavigationInfo;
struct GameInputForceFeedbackMotorInfo;
struct GameInputHapticFeedbackMotorInfo;

struct GameInputDeviceInfo {
    uint32_t infoSize;
    uint16_t vendorId, productId, revisionNumber;
    uint8_t interfaceNumber, collectionNumber;
    GameInputUsage usage;
    GameInputVersion hardwareVersion, firmwareVersion;
    APP_LOCAL_DEVICE_ID deviceId, deviceRootId;
    GameInputDeviceFamily deviceFamily;
    GameInputDeviceCapabilities capabilities;
    GameInputKind supportedInput;
    GameInputRumbleMotors supportedRumbleMotors;
    uint32_t inputReportCount, outputReportCount, featureReportCount;
    uint32_t controllerAxisCount, controllerButtonCount, controllerSwitchCount;
    uint32_t touchPointCount, touchSensorCount;
    uint32_t forceFeedbackMotorCount, hapticFeedbackMotorCount, deviceStringCount;
    uint32_t deviceDescriptorSize;
    GameInputRawDeviceReportInfo const* inputReportInfo;
    GameInputRawDeviceReportInfo const* outputReportInfo;
    GameInputRawDeviceReportInfo const* featureReportInfo;
    GameInputControllerAxisInfo const* controllerAxisInfo;
    GameInputControllerButtonInfo const* controllerButtonInfo;
    GameInputControllerSwitchInfo const* controllerSwitchInfo;
    GameInputKeyboardInfo const* keyboardInfo;
    GameInputMouseInfo const* mouseInfo;
    GameInputTouchSensorInfo const* touchSensorInfo;
    GameInputMotionInfo const* motionInfo;
    GameInputArcadeStickInfo const* arcadeStickInfo;
    GameInputFlightStickInfo const* flightStickInfo;
    GameInputGamepadInfo const* gamepadInfo;
    GameInputRacingWheelInfo const* racingWheelInfo;
    GameInputUiNavigationInfo const* uiNavigationInfo;
    GameInputForceFeedbackMotorInfo const* forceFeedbackMotorInfo;
    GameInputHapticFeedbackMotorInfo const* hapticFeedbackMotorInfo;
    GameInputString const* displayName;
    GameInputString const* deviceStrings;
    void const* deviceDescriptorData;
};
static_assert(sizeof(GameInputDeviceInfo) == 320);
static_assert(offsetof(GameInputDeviceInfo, infoSize) == 0 &&
              offsetof(GameInputDeviceInfo, vendorId) == 4 &&
              offsetof(GameInputDeviceInfo, productId) == 6 &&
              offsetof(GameInputDeviceInfo, revisionNumber) == 8 &&
              offsetof(GameInputDeviceInfo, interfaceNumber) == 10 &&
              offsetof(GameInputDeviceInfo, collectionNumber) == 11 &&
              offsetof(GameInputDeviceInfo, usage) == 12 &&
              offsetof(GameInputDeviceInfo, hardwareVersion) == 16 &&
              offsetof(GameInputDeviceInfo, firmwareVersion) == 24 &&
              offsetof(GameInputDeviceInfo, deviceId) == 32 &&
              offsetof(GameInputDeviceInfo, deviceRootId) == 64 &&
              offsetof(GameInputDeviceInfo, deviceFamily) == 96 &&
              offsetof(GameInputDeviceInfo, capabilities) == 100 &&
              offsetof(GameInputDeviceInfo, supportedInput) == 104 &&
              offsetof(GameInputDeviceInfo, supportedRumbleMotors) == 108 &&
              offsetof(GameInputDeviceInfo, inputReportCount) == 112 &&
              offsetof(GameInputDeviceInfo, outputReportCount) == 116 &&
              offsetof(GameInputDeviceInfo, featureReportCount) == 120 &&
              offsetof(GameInputDeviceInfo, controllerAxisCount) == 124 &&
              offsetof(GameInputDeviceInfo, controllerButtonCount) == 128 &&
              offsetof(GameInputDeviceInfo, controllerSwitchCount) == 132 &&
              offsetof(GameInputDeviceInfo, touchPointCount) == 136 &&
              offsetof(GameInputDeviceInfo, touchSensorCount) == 140 &&
              offsetof(GameInputDeviceInfo, forceFeedbackMotorCount) == 144 &&
              offsetof(GameInputDeviceInfo, hapticFeedbackMotorCount) == 148 &&
              offsetof(GameInputDeviceInfo, deviceStringCount) == 152 &&
              offsetof(GameInputDeviceInfo, deviceDescriptorSize) == 156 &&
              offsetof(GameInputDeviceInfo, inputReportInfo) == 160 &&
              offsetof(GameInputDeviceInfo, outputReportInfo) == 168 &&
              offsetof(GameInputDeviceInfo, featureReportInfo) == 176 &&
              offsetof(GameInputDeviceInfo, controllerAxisInfo) == 184 &&
              offsetof(GameInputDeviceInfo, controllerButtonInfo) == 192 &&
              offsetof(GameInputDeviceInfo, controllerSwitchInfo) == 200 &&
              offsetof(GameInputDeviceInfo, keyboardInfo) == 208 &&
              offsetof(GameInputDeviceInfo, mouseInfo) == 216 &&
              offsetof(GameInputDeviceInfo, touchSensorInfo) == 224 &&
              offsetof(GameInputDeviceInfo, motionInfo) == 232 &&
              offsetof(GameInputDeviceInfo, arcadeStickInfo) == 240 &&
              offsetof(GameInputDeviceInfo, flightStickInfo) == 248 &&
              offsetof(GameInputDeviceInfo, gamepadInfo) == 256 &&
              offsetof(GameInputDeviceInfo, racingWheelInfo) == 264 &&
              offsetof(GameInputDeviceInfo, uiNavigationInfo) == 272 &&
              offsetof(GameInputDeviceInfo, forceFeedbackMotorInfo) == 280 &&
              offsetof(GameInputDeviceInfo, hapticFeedbackMotorInfo) == 288 &&
              offsetof(GameInputDeviceInfo, displayName) == 296 &&
              offsetof(GameInputDeviceInfo, deviceStrings) == 304 &&
              offsetof(GameInputDeviceInfo, deviceDescriptorData) == 312);

struct IGameInput;
struct IGameInputReading;
struct IGameInputDevice;
struct IGameInputDispatcher;
struct IGameInputRawDeviceReport;
struct IGameInputForceFeedbackEffect;
struct GameInputForceFeedbackParams;
struct GameInputHapticFeedbackParams;
struct GameInputTouchState;
struct GameInputMotionState;
struct GameInputArcadeStickState;
struct GameInputFlightStickState;
struct GameInputRacingWheelState;
struct GameInputUiNavigationState;

// One slot of a table: the method's own result and parameters, after the object it runs for.
template<class Method> struct console_abi_slot;
template<class Self, class Result, class... Parameters>
struct console_abi_slot<Result (STDMETHODCALLTYPE Self::*)(Parameters...)> {
    using type = Result (STDMETHODCALLTYPE*)(Self*, Parameters...);
};

// The slots a title calls through, in order: X(name, result, parameters...). The C++ interfaces
// and the C tables below both come from these lists, so a slot cannot move in one view without
// moving in the other.
#define CONSOLE_ABI_INPUT_SLOTS(X)                                                                  \
    X(QueryInterface, HRESULT, REFIID, void**)                                                      \
    X(AddRef, ULONG)                                                                                \
    X(Release, ULONG)                                                                               \
    X(GetCurrentTimestamp, uint64_t)                                                                \
    X(GetCurrentReading, HRESULT, GameInputKind, IGameInputDevice*, IGameInputReading**)             \
    X(GetNextReading, HRESULT, IGameInputReading*, GameInputKind, IGameInputDevice*,                \
      IGameInputReading**)                                                                          \
    X(GetPreviousReading, HRESULT, IGameInputReading*, GameInputKind, IGameInputDevice*,            \
      IGameInputReading**)                                                                          \
    X(GetTemporalReading, HRESULT, uint64_t, IGameInputDevice*, IGameInputReading**)                \
    X(RegisterReadingCallback, HRESULT, IGameInputDevice*, GameInputKind, float, void*,             \
      GameInputReadingCallback, GameInputCallbackToken*)                                            \
    X(RegisterDeviceCallback, HRESULT, IGameInputDevice*, GameInputKind, GameInputDeviceStatus,     \
      GameInputEnumerationKind, void*, GameInputDeviceCallback, GameInputCallbackToken*)            \
    X(RegisterGuideButtonCallback, HRESULT, IGameInputDevice*, void*, GameInputGuideButtonCallback, \
      GameInputCallbackToken*)                                                                      \
    X(RegisterKeyboardLayoutCallback, HRESULT, IGameInputDevice*, void*,                            \
      GameInputKeyboardLayoutCallback, GameInputCallbackToken*)                                     \
    X(StopCallback, void, GameInputCallbackToken)                                                   \
    X(UnregisterCallback, bool, GameInputCallbackToken, uint64_t)                                   \
    X(CreateDispatcher, HRESULT, IGameInputDispatcher**)                                            \
    X(CreateAggregateDevice, HRESULT, GameInputKind, IGameInputDevice**)                            \
    X(FindDeviceFromId, HRESULT, APP_LOCAL_DEVICE_ID const*, IGameInputDevice**)                    \
    X(FindDeviceFromObject, HRESULT, IUnknown*, IGameInputDevice**)                                 \
    X(FindDeviceFromPlatformHandle, HRESULT, HANDLE, IGameInputDevice**)                            \
    X(FindDeviceFromPlatformString, HRESULT, LPCWSTR, IGameInputDevice**)                           \
    X(EnableOemDeviceSupport, HRESULT, uint16_t, uint16_t, uint8_t, uint8_t)                        \
    X(SetFocusPolicy, void, GameInputFocusPolicy)

#define CONSOLE_ABI_READING_SLOTS(X)                                                                \
    X(QueryInterface, HRESULT, REFIID, void**)                                                      \
    X(AddRef, ULONG)                                                                                \
    X(Release, ULONG)                                                                               \
    X(GetInputKind, GameInputKind)                                                                  \
    X(GetSequenceNumber, uint64_t, GameInputKind)                                                   \
    X(GetTimestamp, uint64_t)                                                                       \
    X(GetDevice, void, IGameInputDevice**)                                                          \
    X(GetRawReport, bool, IGameInputRawDeviceReport**)                                              \
    X(GetControllerAxisCount, uint32_t)                                                             \
    X(GetControllerAxisState, uint32_t, uint32_t, float*)                                           \
    X(GetControllerButtonCount, uint32_t)                                                           \
    X(GetControllerButtonState, uint32_t, uint32_t, bool*)                                          \
    X(GetControllerSwitchCount, uint32_t)                                                           \
    X(GetControllerSwitchState, uint32_t, uint32_t, GameInputSwitchPosition*)                       \
    X(GetKeyCount, uint32_t)                                                                        \
    X(GetKeyState, uint32_t, uint32_t, GameInputKeyState*)                                          \
    X(GetMouseState, bool, GameInputMouseState*)                                                    \
    X(GetTouchCount, uint32_t)                                                                      \
    X(GetTouchState, uint32_t, uint32_t, GameInputTouchState*)                                      \
    X(GetMotionState, bool, GameInputMotionState*)                                                  \
    X(GetArcadeStickState, bool, GameInputArcadeStickState*)                                        \
    X(GetFlightStickState, bool, GameInputFlightStickState*)                                        \
    X(GetGamepadState, bool, GameInputGamepadState*)                                                \
    X(GetRacingWheelState, bool, GameInputRacingWheelState*)                                        \
    X(GetUiNavigationState, bool, GameInputUiNavigationState*)

#define CONSOLE_ABI_DEVICE_SLOTS(X)                                                                 \
    X(QueryInterface, HRESULT, REFIID, void**)                                                      \
    X(AddRef, ULONG)                                                                                \
    X(Release, ULONG)                                                                               \
    X(GetDeviceInfo, GameInputDeviceInfo const*)                                                    \
    X(GetDeviceStatus, GameInputDeviceStatus)                                                       \
    X(GetBatteryState, void, GameInputBatteryState*)                                                \
    X(CreateForceFeedbackEffect, HRESULT, uint32_t, GameInputForceFeedbackParams const*,            \
      IGameInputForceFeedbackEffect**)                                                              \
    X(IsForceFeedbackMotorPoweredOn, bool, uint32_t)                                                \
    X(SetForceFeedbackMotorGain, void, uint32_t, float)                                             \
    X(SetHapticMotorState, HRESULT, uint32_t, GameInputHapticFeedbackParams const*)                 \
    X(SetRumbleState, void, GameInputRumbleParams const*)                                           \
    X(SetInputSynchronizationState, void, bool)                                                     \
    X(SendInputSynchronizationHint, void)                                                           \
    X(PowerOff, void)                                                                               \
    X(CreateRawDeviceReport, HRESULT, uint32_t, GameInputRawDeviceReportKind,                       \
      IGameInputRawDeviceReport**)                                                                  \
    X(GetRawDeviceFeature, HRESULT, uint32_t, IGameInputRawDeviceReport**)                          \
    X(SetRawDeviceFeature, HRESULT, IGameInputRawDeviceReport*)                                     \
    X(SendRawDeviceOutput, HRESULT, IGameInputRawDeviceReport*)                                     \
    X(SendRawDeviceOutputWithResponse, HRESULT, IGameInputRawDeviceReport*,                         \
      IGameInputRawDeviceReport**)                                                                  \
    X(ExecuteRawDeviceIoControl, HRESULT, uint32_t, size_t, void const*, size_t, void*, size_t*)    \
    X(AcquireExclusiveRawDeviceAccess, bool, uint64_t)                                              \
    X(ReleaseExclusiveRawDeviceAccess, void)

// The view a guest calls: one virtual slot per entry, in order.
#define CONSOLE_ABI_DECLARE_SLOT(name, result, ...)                                                 \
    virtual result STDMETHODCALLTYPE name(__VA_ARGS__) = 0;
struct IGameInput { CONSOLE_ABI_INPUT_SLOTS(CONSOLE_ABI_DECLARE_SLOT) };
struct IGameInputReading { CONSOLE_ABI_READING_SLOTS(CONSOLE_ABI_DECLARE_SLOT) };
struct IGameInputDevice { CONSOLE_ABI_DEVICE_SLOTS(CONSOLE_ABI_DECLARE_SLOT) };
#undef CONSOLE_ABI_DECLARE_SLOT

// The table the provider fills: one function pointer per entry, taking the object first.
#define CONSOLE_ABI_INPUT_SLOT(name, ...) console_abi_slot<decltype(&IGameInput::name)>::type name;
#define CONSOLE_ABI_READING_SLOT(name, ...)                                                         \
    console_abi_slot<decltype(&IGameInputReading::name)>::type name;
#define CONSOLE_ABI_DEVICE_SLOT(name, ...)                                                          \
    console_abi_slot<decltype(&IGameInputDevice::name)>::type name;
struct IGameInputVtbl { CONSOLE_ABI_INPUT_SLOTS(CONSOLE_ABI_INPUT_SLOT) };
struct IGameInputReadingVtbl { CONSOLE_ABI_READING_SLOTS(CONSOLE_ABI_READING_SLOT) };
struct IGameInputDeviceVtbl { CONSOLE_ABI_DEVICE_SLOTS(CONSOLE_ABI_DEVICE_SLOT) };
#undef CONSOLE_ABI_INPUT_SLOT
#undef CONSOLE_ABI_READING_SLOT
#undef CONSOLE_ABI_DEVICE_SLOT
#undef CONSOLE_ABI_INPUT_SLOTS
#undef CONSOLE_ABI_READING_SLOTS
#undef CONSOLE_ABI_DEVICE_SLOTS
#undef CONSOLE_ABI_FLAGS

// A guest holds an interface as a single table pointer, which is also the shape the provider
// hands out, so the two views address the same object.
static_assert(sizeof(IGameInput) == sizeof(void*) && sizeof(IGameInputReading) == sizeof(void*) &&
              sizeof(IGameInputDevice) == sizeof(void*));
static_assert(sizeof(IGameInputVtbl) == 176 && sizeof(IGameInputReadingVtbl) == 200 &&
              sizeof(IGameInputDeviceVtbl) == 176);
static_assert(offsetof(IGameInputVtbl, GetCurrentReading) == 32 &&
              offsetof(IGameInputVtbl, RegisterDeviceCallback) == 72 &&
              offsetof(IGameInputVtbl, StopCallback) == 96 &&
              offsetof(IGameInputVtbl, UnregisterCallback) == 104);
static_assert(offsetof(IGameInputReadingVtbl, GetKeyState) == 120 &&
              offsetof(IGameInputReadingVtbl, GetGamepadState) == 176);
static_assert(offsetof(IGameInputDeviceVtbl, GetDeviceInfo) == 24 &&
              offsetof(IGameInputDeviceVtbl, SetRumbleState) == 80);
// The guide-button slot takes the device, the context, its own callback and the token, and no
// button filter or focus policy.
static_assert(std::is_same_v<decltype(IGameInputVtbl::RegisterGuideButtonCallback),
                             HRESULT (STDMETHODCALLTYPE*)(IGameInput*, IGameInputDevice*, void*,
                                                          GameInputGuideButtonCallback,
                                                          GameInputCallbackToken*)>);

STDAPI GameInputCreate(IGameInput** gameInput);

// A reading the provider cannot serve, and one that references a reading it no longer keeps.
#define GAMEINPUT_E_DEVICE_DISCONNECTED _HRESULT_TYPEDEF_(0x838A0001L)
#define GAMEINPUT_E_DEVICE_NOT_FOUND _HRESULT_TYPEDEF_(0x838A0002L)
#define GAMEINPUT_E_READING_NOT_FOUND _HRESULT_TYPEDEF_(0x838A0003L)
#define GAMEINPUT_E_REFERENCE_READING_TOO_OLD _HRESULT_TYPEDEF_(0x838A0004L)
#define GAMEINPUT_E_TIMESTAMP_OUT_OF_RANGE _HRESULT_TYPEDEF_(0x838A0005L)
