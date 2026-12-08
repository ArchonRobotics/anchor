// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Standalone: g++ -std=c++17 -I../include sparse_timing_test.cpp -o /tmp/sparse_timing_test
#include "sparse_timing.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>

using Packet = std::pair<SparseHumanWindow, SparseWindowTiming>;
Packet Make(int last, double origin = 10.0, double period = .020, std::int64_t session = 0) {
    Packet packet;
    auto& [w, t] = packet;
    t.session = {42, session}; t.clock = 123;
    for (int i=0;i<5;++i) {
        const int id = last-4+i;
        const double time = origin+id*period;
        t.ids[i]=id; t.times[i]=time; w.frame_indices.push_back(id);
        for (int j=0;j<5;++j) {
            w.positions.push_back({time, double(j), 0.0});
            w.orientations.push_back({std::cos(time/2), 0.0, 0.0, std::sin(time/2)});
        }
    }
    return packet;
}
void Near(double a, double b, double eps=1e-8) { assert(std::abs(a-b)<eps); }

template <typename Action> void InvalidArgument(Action action) {
    bool rejected=false;
    try { action(); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
}

void TestLegacySourceTimeout() {
    SparseTimingOptions defaults;
    assert(!defaults.buffered); // Protection does not enable delayed resampling.
    assert(defaults.source_timeout_ms==500.0);
    defaults.Validate();
    SparseSourceTimeout timeout;
    assert(!timeout.CheckTimeout(100)); // No V5 source has been observed yet.
    timeout.Observe(100);
    assert(!timeout.CheckTimeout(100.499999));
    assert(timeout.CheckTimeout(100.5));
    assert(timeout.Expired());
    timeout.Observe(101);
    assert(timeout.CheckTimeout(101)); // A recovery packet cannot unlock it.
    timeout.Reset();
    assert(!timeout.Expired());
    assert(!timeout.CheckTimeout(200));
    timeout.Observe(200);
    timeout.Observe(200.4);
    assert(!timeout.CheckTimeout(200.899999));
    assert(timeout.CheckTimeout(200.9)); // Valid legacy heartbeat renews liveness.

    SparseSourceTimeout delayed(125);
    delayed.Observe(10);
    delayed.Observe(10.125); // Observe must expire BEFORE updating the heartbeat.
    assert(delayed.Expired());
    delayed.Reset();
    delayed.Observe(20);
    assert(!delayed.CheckTimeout(20.124999));
    assert(delayed.CheckTimeout(20.125));

    SparseSourceTimeout disabled(0);
    disabled.Observe(1);
    assert(!disabled.CheckTimeout(1e8));
    assert(!disabled.Expired());
    defaults.source_timeout_ms=0;
    defaults.Validate();

    for (double invalid : {-1.0, std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
        InvalidArgument([&] { SparseSourceTimeout rejected(invalid); });
        defaults.source_timeout_ms=invalid;
        InvalidArgument([&] { defaults.Validate(); });
        InvalidArgument([&] { disabled.Observe(invalid); });
        InvalidArgument([&] { disabled.CheckTimeout(invalid); });
        assert(!disabled.Expired());
    }
}

void TestTimedLegacyValidationDoesNotRefreshOldSamples() {
    SparseTimingOptions options; // Validation does not require buffered sampling.
    options.stale_ms=125;
    SparseTimeBuffer validator(options,123);
    auto packet=Make(4);
    assert(validator.Push(packet.first,packet.second,10.08));
    auto invalid=Make(5);
    invalid.second.times[4]=std::numeric_limits<double>::quiet_NaN();
    assert(!validator.Push(invalid.first,invalid.second,10.16));
    assert(validator.Push(packet.first,packet.second,10.20));
    assert(!validator.CheckTimeout(10.204999));
    assert(validator.CheckTimeout(10.205));
    auto fresh=Make(20);
    assert(validator.Push(fresh.first,fresh.second,10.40));
    assert(validator.Expired()); // New timed samples cannot remove the latch.
    validator.Reset();
    assert(validator.Push(fresh.first,fresh.second,10.40));
    assert(!validator.Expired());
}

void TestZeroBufferStartup() {
    SparseTimingOptions options; options.buffered=true; options.buffer_ms=0;
    SparseTimeBuffer cache(options,123);
    SparseHumanWindow output;
    // A real same-clock sample always precedes reception/control. Zero extra
    // buffer must start despite this lag, holding only the uncovered tail.
    for (int i=4;i<254;++i) {
        auto p=Make(i);
        const double latest=p.second.times.back();
        assert(cache.Push(p.first,p.second,latest+.001));
        assert(cache.SampleAt(latest+.002,output));
        for (int f=0;f<5;++f)
            Near(output.positions[f*5][0],std::min(latest,latest+.002-.080+f*.020));
    }
    assert(cache.Stats(15.062).underruns==250);
    assert(cache.CheckTimeout(15.56)); // Tail holding must not extend liveness.
    assert(!cache.SampleAt(15.56,output));

    SparseTimeBuffer uncovered(options,123);
    auto p=Make(4);
    assert(uncovered.Push(p.first,p.second,10.081));
    assert(!uncovered.SampleAt(10.15,output)); // Current target still needs coverage.

    // Positive buffers retain full-window warmup and their configured delay.
    for (double buffer : {20.0,40.0}) {
        options.buffer_ms=buffer;
        SparseTimeBuffer buffered(options,123);
        assert(buffered.Push(p.first,p.second,10.081));
        assert(!buffered.SampleAt(10.082,output));
        assert(buffered.SampleAt(10.08+buffer/1000,output));
        Near(output.positions[5][0],10.02);
        assert(buffered.Stats(10.08+buffer/1000).underruns==0);
    }
}

void TestResetSessionHistory() {
    SparseTimingOptions options; options.buffered=true;
    SparseTimeBuffer cache(options,999);
    SparseHumanWindow output;
    auto a=Make(4,10000); a.second.session={111,3};
    assert(cache.Push(a.first,a.second,50));
    assert(cache.SampleAt(50.04,output));
    const auto generation=output.timing_session;
    assert(cache.CheckTimeout(50.5));
    cache.Reset();
    cache.Reset(); // Repeated resets must preserve the last session identity.
    auto rollback=a; rollback.second.session[1]=2;
    assert(!cache.Push(rollback.first,rollback.second,60));
    // Manual recovery permits the SAME session, remaps relative time, and
    // emits a new generation so the controller rebuilds its spatial anchors.
    auto resumed=Make(5,10000); resumed.second.session=a.second.session;
    assert(cache.Push(resumed.first,resumed.second,60));
    assert(cache.SampleAt(60.04,output));
    assert(output.timing_session>generation);
    Near(output.positions[5][0],10000.04);

    cache.Reset();
    auto b=Make(4,20000); b.second.session={222,0};
    assert(cache.Push(b.first,b.second,60.05));
    assert(!cache.Push(a.first,a.second,60.06));
    assert(cache.Push(b.first,b.second,60.07));
    assert(cache.SampleAt(60.09,output));
    Near(output.positions[5][0],20000.02);
    cache.Reset();
    assert(!cache.Push(a.first,a.second,60.10));
    assert(cache.Push(b.first,b.second,60.11));

    // Reset must not bypass the bounded retired-session history either.
    SparseTimeBuffer bounded(options,999);
    for (int i=0;i<=256;++i) {
        auto p=Make(4); p.second.session={1000+i,0};
        assert(bounded.Push(p.first,p.second,100+i));
        bounded.Reset();
    }
    auto excess=Make(4); excess.second.session={1257,0};
    assert(!bounded.Push(excess.first,excess.second,357));
    excess.second.session={1256,0};
    assert(bounded.Push(excess.first,excess.second,357)); // Same-session resume is allowed.
}

int main(int argc, char**) {
    if (argc>1) { std::cout << SparseMonotonicClockId() << '\n'; return 0; }
    TestLegacySourceTimeout();
    TestTimedLegacyValidationDoesNotRefreshOldSamples();
    TestZeroBufferStartup();
    TestResetSessionHistory();
    SparseTimingOptions options; options.buffered=true;
    // Known same-clock sampling at 50 Hz, jitter up to 35 ms, dropped packets.
    SparseTimeBuffer cache(options, 123);
    struct Event { double arrival; Packet packet; };
    std::vector<Event> events;
    for (int i=4;i<150;++i) {
        if (i==70 || i==71) continue; // overlapping five-frame windows repair the loss
        auto p=Make(i);
        const double jitter = (i%4)*.010;
        events.push_back({p.second.times.back()+jitter, p});
    }
    std::sort(events.begin(), events.end(), [](const auto& a,const auto& b) { return a.arrival<b.arrival; });
    std::size_t next=0;
    SparseHumanWindow output;
    for (int tick=0;tick<150;++tick) {
        const double now=10+tick*.020;
        while (next<events.size() && events[next].arrival<=now+1e-9) {
            const auto& event=events[next++];
            assert(cache.Push(event.packet.first,event.packet.second,event.arrival));
        }
        const bool ready=cache.SampleAt(now,output);
        if (tick>=8) {
            assert(ready);
            for(int f=0;f<5;++f) {
                const double expected=now-.100+(f-1)*.020;
                Near(output.positions[f*5][0],expected);
                Near(std::abs(output.orientations[f*5][0]*std::cos(expected/2)+
                              output.orientations[f*5][3]*std::sin(expected/2)),1.0);
            }
        }
    }
    assert(cache.Stats(13).underruns==0);
    // No extrapolation: advancing all slots past the last sample extinguishes
    // old relocate displacement, even if old packets keep arriving.
    auto final=Make(149);
    assert(cache.Push(final.first,final.second,13.1));
    assert(cache.SampleAt(13.3,output));
    for(int f=0;f<5;++f) Near(output.positions[f*5][0],final.second.times.back());
    assert(cache.CheckTimeout(13.48)); // exactly 500 ms since true last sample
    assert(!cache.SampleAt(13.48,output));
    auto recovered=Make(180);
    assert(cache.Push(recovered.first,recovered.second,13.60));
    assert(!cache.SampleAt(13.60,output)); // manually latched
    cache.Reset();
    assert(cache.Push(recovered.first,recovered.second,13.60));
    assert(cache.SampleAt(13.64,output));
    // A new session resets the temporal alignment and rejects rollback.
    auto restarted=Make(4,13.6,.020,1);
    assert(cache.Push(restarted.first,restarted.second,13.68));
    const auto generation=output.timing_session;
    assert(cache.SampleAt(13.72,output));
    assert(output.timing_session>generation);
    assert(!cache.Push(recovered.first,recovered.second,13.73));
    // Cross-machine clocks may differ by arbitrary amounts; the first arrival
    // anchors relative time, so the same interval schedule must give identical output.
    SparseTimeBuffer remote(options,999);
    auto far=Make(4,10000);
    assert(remote.Push(far.first,far.second,50));
    assert(remote.SampleAt(50.04,output));
    Near(output.positions[5][0],10000.02);
    assert(remote.Stats(50.04).relative_clock);
    // Irregular acquisition, including a quaternion sign change, still has
    // analytically correct SLERP and position at each control slot.
    SparseTimeBuffer irregular(options,123);
    auto irregular_packet=Make(4,20,.030);
    for (double& q:irregular_packet.first.orientations[10]) q=-q;
    assert(irregular.Push(irregular_packet.first,irregular_packet.second,20.12));
    assert(irregular.SampleAt(20.14,output));
    Near(output.positions[5][0],20.04);
    Near(std::abs(output.orientations[10][0]*std::cos(20.06/2)+output.orientations[10][3]*std::sin(20.06/2)),1);
    // Large sample holes hold the previous sample; no fabricated motion bridge.
    SparseTimeBuffer hole(options,123);
    auto sparse=Make(4,30,.150);
    assert(hole.Push(sparse.first,sparse.second,30.6));
    assert(hole.SampleAt(30.62,output));
    Near(output.positions[5][0],30.45);
    assert(hole.Stats(30.62).underruns==1);
    // Bounds and transactional rejection of malformed/conflicting data.
    SparseTimeBuffer bounded(options,123);
    for(int i=4;i<1000;++i) {
        auto p=Make(i,40,.001);
        assert(bounded.Push(p.first,p.second,40+i*.001));
    }
    assert(bounded.Stats(41).samples<=256);
    auto conflict=Make(999,40,.001);
    conflict.first.positions[0][0]+=1;
    assert(!bounded.Push(conflict.first,conflict.second,41));
    auto bad=Make(1000,40,.001); bad.second.times[2]=NAN;
    assert(!bounded.Push(bad.first,bad.second,41));
    assert(bounded.Stats(41).samples<=256);
    // Constant pose duplicates keep the original timestamp and cannot extend liveness.
    SparseTimeBuffer held(options,123);
    auto p=Make(4,50);
    assert(held.Push(p.first,p.second,50.08));
    for (int i=0;i<20;++i) assert(held.Push(p.first,p.second,50.09+i*.02));
    assert(held.CheckTimeout(50.58));
    assert(held.Stats(50.58).holds==1);
    std::cout << "PASS: jitter, packet loss, interpolation, underrun, timeout latch, sessions, clocks, bounds\n";
}
