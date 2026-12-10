"""Fast live capture: Npcap/libpcap -> Pkt, without building scapy objects.

scapy's full packet parsing managed ~1,900 packets/s on this project's laptop,
so a flood overran it and packets were silently lost. This reads only the first
bytes of each packet (the headers, all the flow meter needs), decodes them with
struct, gives the driver a large buffer, and reports any drops.
"""
from __future__ import annotations

import socket
import struct
import threading
from ctypes import POINTER, byref, c_ubyte, create_string_buffer, string_at
from pathlib import Path

from .flowmeter import FlowMeter, Pkt

SNAPLEN = 160                    # bytes kept per packet: headers only
BUFFER_BYTES = 64 * 1024 * 1024  # kernel buffer, absorbs bursts while flows are scored
ETHERNET, NULL, RAW = 1, 0, (12, 14, 101)


def parse_raw(data: bytes, ts: float, wire_len: int, linktype: int = ETHERNET) -> Pkt | None:
    """Frame bytes -> Pkt (IPv4/IPv6 with TCP/UDP), else None. Same result as parse_packet()."""
    try:
        if linktype == ETHERNET:
            off = 14
            etype = (data[12] << 8) | data[13]
            while etype in (0x8100, 0x88A8):             # VLAN tags
                etype = (data[off + 2] << 8) | data[off + 3]
                off += 4
            if etype not in (0x0800, 0x86DD):
                return None
        else:
            off = 4 if linktype == NULL else 0
        version = data[off] >> 4
        if version == 4:
            ihl = (data[off] & 0x0F) * 4
            total, frag = struct.unpack_from("!H2xH", data, off + 2)
            if frag & 0x1FFF:                            # later fragment: no TCP/UDP header
                return None
            proto = data[off + 9]
            src, dst = socket.inet_ntoa(data[off + 12:off + 16]), socket.inet_ntoa(data[off + 16:off + 20])
            l4_len = (total or wire_len - off) - ihl     # total is 0 on offloaded jumbo sends
            l4 = off + ihl
        elif version == 6:
            plen, proto = struct.unpack_from("!HB", data, off + 4)
            src = socket.inet_ntop(socket.AF_INET6, data[off + 8:off + 24])
            dst = socket.inet_ntop(socket.AF_INET6, data[off + 24:off + 40])
            l4 = off + 40
            l4_len = plen or wire_len - l4
        else:
            return None
        if proto == 6:
            sport, dport = struct.unpack_from("!HH", data, l4)
            flags, window = data[l4 + 13], (data[l4 + 14] << 8) | data[l4 + 15]
            return Pkt(ts, src, dst, sport, dport, 6, max(l4_len - (data[l4 + 12] >> 4) * 4, 0),
                       fin=bool(flags & 0x01), window=window, syn=(flags & 0x12) == 0x02)
        if proto == 17:
            sport, dport, ulen = struct.unpack_from("!HHH", data, l4)
            return Pkt(ts, src, dst, sport, dport, 17, max((ulen or l4_len) - 8, 0))
    except (IndexError, struct.error):                   # truncated or malformed
        pass
    return None


class LiveCapture(threading.Thread):
    """Reads one interface in a background thread and feeds a FlowMeter."""

    def __init__(self, iface: str, meter: FlowMeter, save_pcap: Path | None = None):
        super().__init__(daemon=True)
        from scapy.arch import libpcap  # noqa: F401  (finds and loads Npcap on Windows)
        from scapy.interfaces import network_name
        from scapy.libs import winpcapy as wp

        self.wp, self.meter = wp, meter
        self._stop_flag = threading.Event()
        self.error: Exception | None = None
        err = create_string_buffer(wp.PCAP_ERRBUF_SIZE)
        self.handle = wp.pcap_create(network_name(iface).encode(), err)
        if not self.handle:
            raise OSError(err.value.decode(errors="replace"))
        wp.pcap_set_snaplen(self.handle, SNAPLEN)
        wp.pcap_set_promisc(self.handle, 1)
        wp.pcap_set_timeout(self.handle, 100)
        wp.pcap_set_buffer_size(self.handle, BUFFER_BYTES)
        if wp.pcap_activate(self.handle) < 0:
            raise OSError(wp.pcap_geterr(self.handle).decode(errors="replace"))
        prog = wp.bpf_program()
        if (wp.pcap_compile(self.handle, byref(prog), create_string_buffer(b"ip or ip6"), 1, -1) < 0
                or wp.pcap_setfilter(self.handle, byref(prog)) < 0):
            raise OSError(wp.pcap_geterr(self.handle).decode(errors="replace"))
        self.linktype = wp.pcap_datalink(self.handle)
        self._pcap = None
        if save_pcap:
            self._pcap = open(save_pcap, "wb", buffering=1 << 20)
            self._pcap.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, SNAPLEN, self.linktype))

    def run(self):
        wp, meter = self.wp, self.meter
        header, data = POINTER(wp.pcap_pkthdr)(), POINTER(c_ubyte)()
        try:
            while not self._stop_flag.is_set():
                n = wp.pcap_next_ex(self.handle, byref(header), byref(data))
                if n == 0:
                    continue                             # timeout, nothing arrived
                if n < 0:
                    raise OSError(wp.pcap_geterr(self.handle).decode(errors="replace"))
                h = header.contents
                raw, sec, usec = string_at(data, h.caplen), h.ts.tv_sec, h.ts.tv_usec
                if self._pcap:
                    self._pcap.write(struct.pack("<IIII", sec, usec, h.caplen, h.len) + raw)
                meter.add(parse_raw(raw, sec + usec / 1e6, h.len, self.linktype))
        except Exception as e:                           # reported by the main loop
            self.error = e

    def dropped(self) -> int:
        """Packets the driver had to throw away because we read too slowly."""
        st = self.wp.pcap_stat()
        if not self.handle or self.wp.pcap_stats(self.handle, byref(st)) != 0:
            return -1
        return int(st.ps_drop)

    def stop(self) -> int:
        """Stop reading; returns the number of dropped packets."""
        self._stop_flag.set()
        self.join(timeout=5)
        lost = self.dropped()
        if not self.is_alive():
            self.wp.pcap_close(self.handle)
            self.handle = None
        if self._pcap:
            self._pcap.close()
        return lost


def flows_from_header_pcap(path: str | Path) -> list[dict]:
    """Rebuild flows from a file written with save_pcap (e.g. after the flow meter changes)."""
    meter = FlowMeter()
    with open(path, "rb") as fh:
        linktype = struct.unpack("<IHHiIII", fh.read(24))[6]
        while len(head := fh.read(16)) == 16:
            sec, usec, cap, wire = struct.unpack("<IIII", head)
            meter.add(parse_raw(fh.read(cap), sec + usec / 1e6, wire, linktype))
    meter.flush()
    return meter.pop_finished()
