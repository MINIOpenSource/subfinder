package ctq

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"math/bits"
	"strings"
	"sync"

	"github.com/klauspost/compress/snappy"
	"github.com/klauspost/compress/zstd"
)

// Parquet physical types used by byte-array columns.
const (
	typeByteArray         int32 = 6
	typeFixedLenByteArray int32 = 7
)

// Parquet repetition types.
const (
	repOptional int32 = 1
	repRepeated int32 = 2
)

// Parquet encodings supported for byte-array columns.
const (
	encPlain           int32 = 0
	encPlainDictionary int32 = 2
	encRLEDictionary   int32 = 8
)

// Parquet compression codecs.
const (
	codecUncompressed int32 = 0
	codecSnappy       int32 = 1
	codecGzip         int32 = 2
	codecZstd         int32 = 6
	codecLZ4Raw       int32 = 7
)

// Parquet page types.
const (
	pageData       int32 = 0
	pageDictionary int32 = 2
	pageDataV2     int32 = 3
)

type schemaElement struct {
	physType       int32
	hasType        bool
	typeLength     int32
	repetitionType int32
	hasRepetition  bool
	name           string
	numChildren    int32
}

type leafColumn struct {
	index      int
	path       string
	physType   int32
	typeLength int32
	maxDef     int
	maxRep     int
}

type statistics struct {
	maxDeprecated []byte
	minDeprecated []byte
	maxValue      []byte
	minValue      []byte
	hasMinMax     bool
}

func (s statistics) effectiveMin() []byte {
	if len(s.minValue) > 0 {
		return s.minValue
	}
	return s.minDeprecated
}

func (s statistics) effectiveMax() []byte {
	if len(s.maxValue) > 0 {
		return s.maxValue
	}
	return s.maxDeprecated
}

type columnChunkMeta struct {
	codec                int32
	numValues            int64
	totalCompressedSize  int64
	dataPageOffset       int64
	dictionaryPageOffset int64
	hasDictionaryOffset  bool
	stats                statistics
}

// chunkRange returns the exact [offset, length) byte range in the Parquet file for this ColumnChunk.
func (c columnChunkMeta) chunkRange() (int64, int64) {
	start := c.dataPageOffset
	if c.hasDictionaryOffset && c.dictionaryPageOffset > 0 && c.dictionaryPageOffset < start {
		start = c.dictionaryPageOffset
	}
	return start, c.totalCompressedSize
}

type rowGroupMeta struct {
	columns []columnChunkMeta
	numRows int64
}

type fileMetaData struct {
	schema     []schemaElement
	rowGroups  []rowGroupMeta
	leaves     []leafColumn
	leafByPath map[string]int
}

type pageHeader struct {
	pageType             int32
	uncompressedPageSize int32
	compressedPageSize   int32
	numValues            int32
	encoding             int32
	dictNumValues        int32
	isV2                 bool
	v2DefByteLen         int32
	v2RepByteLen         int32
	v2IsCompressed       bool
}

// thriftReader implements a compact Apache Thrift Compact Protocol reader.
type thriftReader struct {
	buf []byte
	pos int
}

func (r *thriftReader) readByte() (byte, error) {
	if r.pos >= len(r.buf) {
		return 0, fmt.Errorf("thrift EOF at %d", r.pos)
	}
	b := r.buf[r.pos]
	r.pos++
	return b, nil
}

func (r *thriftReader) readVarint() (uint64, error) {
	var res uint64
	var shift uint
	for {
		if r.pos >= len(r.buf) {
			return 0, fmt.Errorf("thrift varint EOF at %d", r.pos)
		}
		b := r.buf[r.pos]
		r.pos++
		res |= uint64(b&0x7f) << shift
		if (b & 0x80) == 0 {
			return res, nil
		}
		shift += 7
		if shift >= 64 {
			return 0, fmt.Errorf("thrift varint overflow")
		}
	}
}

func (r *thriftReader) readZigZag32() (int32, error) {
	v, err := r.readVarint()
	if err != nil {
		return 0, err
	}
	u := uint32(v)
	return int32((u >> 1) ^ uint32(-(int32(u & 1)))), nil
}

func (r *thriftReader) readZigZag64() (int64, error) {
	v, err := r.readVarint()
	if err != nil {
		return 0, err
	}
	return int64((v >> 1) ^ uint64(-(int64(v & 1)))), nil
}

func (r *thriftReader) readBytes() ([]byte, error) {
	lnU, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	ln := int(lnU)
	if ln < 0 || r.pos+ln > len(r.buf) {
		return nil, fmt.Errorf("thrift binary len %d out of bounds at %d/%d", ln, r.pos, len(r.buf))
	}
	out := make([]byte, ln)
	copy(out, r.buf[r.pos:r.pos+ln])
	r.pos += ln
	return out, nil
}

func (r *thriftReader) readString() (string, error) {
	lnU, err := r.readVarint()
	if err != nil {
		return "", err
	}
	ln := int(lnU)
	if ln < 0 || r.pos+ln > len(r.buf) {
		return "", fmt.Errorf("thrift string len %d out of bounds", ln)
	}
	s := string(r.buf[r.pos : r.pos+ln])
	r.pos += ln
	return s, nil
}

func (r *thriftReader) readFieldHeader(lastID int16) (fid int16, ttype byte, stop bool, err error) {
	hdr, err := r.readByte()
	if err != nil {
		return 0, 0, false, err
	}
	if hdr == 0 {
		return 0, 0, true, nil
	}
	delta := int16((hdr >> 4) & 0x0f)
	ttype = hdr & 0x0f
	if delta == 0 {
		z, err := r.readZigZag32()
		if err != nil {
			return 0, 0, false, err
		}
		fid = int16(z)
	} else {
		fid = lastID + delta
	}
	return fid, ttype, false, nil
}

func (r *thriftReader) readListHeader() (count int, elemType byte, err error) {
	b, err := r.readByte()
	if err != nil {
		return 0, 0, err
	}
	sz := int((b >> 4) & 0x0f)
	elemType = b & 0x0f
	if sz == 15 {
		v, err := r.readVarint()
		if err != nil {
			return 0, 0, err
		}
		sz = int(v)
	}
	return sz, elemType, nil
}

func (r *thriftReader) skipValue(ttype byte, depth int) error {
	if depth > 32 {
		return fmt.Errorf("thrift skip depth exceeded")
	}
	switch ttype {
	case 1, 2: // bool true/false
		return nil
	case 3: // byte
		_, err := r.readByte()
		return err
	case 4, 5, 6: // i16, i32, i64
		_, err := r.readVarint()
		return err
	case 7: // double (8 bytes)
		if r.pos+8 > len(r.buf) {
			return fmt.Errorf("thrift skip double EOF")
		}
		r.pos += 8
		return nil
	case 8: // binary
		lnU, err := r.readVarint()
		if err != nil {
			return err
		}
		ln := int(lnU)
		if ln < 0 || r.pos+ln > len(r.buf) {
			return fmt.Errorf("thrift skip binary EOF")
		}
		r.pos += ln
		return nil
	case 9, 10: // list, set
		cnt, et, err := r.readListHeader()
		if err != nil {
			return err
		}
		for i := 0; i < cnt; i++ {
			if err := r.skipValue(et, depth+1); err != nil {
				return err
			}
		}
		return nil
	case 11: // map
		cntU, err := r.readVarint()
		if err != nil {
			return err
		}
		cnt := int(cntU)
		if cnt == 0 {
			return nil
		}
		kv, err := r.readByte()
		if err != nil {
			return err
		}
		kt, vt := (kv>>4)&0x0f, kv&0x0f
		for i := 0; i < cnt; i++ {
			if err := r.skipValue(kt, depth+1); err != nil {
				return err
			}
			if err := r.skipValue(vt, depth+1); err != nil {
				return err
			}
		}
		return nil
	case 12: // struct
		var last int16
		for {
			fid, ft, stop, err := r.readFieldHeader(last)
			if err != nil {
				return err
			}
			if stop {
				return nil
			}
			last = fid
			if err := r.skipValue(ft, depth+1); err != nil {
				return err
			}
		}
	case 13: // uuid (16 bytes)
		if r.pos+16 > len(r.buf) {
			return fmt.Errorf("thrift skip uuid EOF")
		}
		r.pos += 16
		return nil
	default:
		return fmt.Errorf("unknown thrift compact type %d at pos %d", ttype, r.pos)
	}
}

func parseFileMetaData(raw []byte) (*fileMetaData, error) {
	r := &thriftReader{buf: raw}
	md := &fileMetaData{leafByPath: make(map[string]int)}
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return nil, err
		}
		if stop {
			break
		}
		last = fid
		switch {
		case fid == 2 && ft == 9:
			cnt, _, lerr := r.readListHeader()
			if lerr != nil {
				return nil, lerr
			}
			md.schema = make([]schemaElement, cnt)
			for i := 0; i < cnt; i++ {
				se, serr := parseSchemaElement(r)
				if serr != nil {
					return nil, serr
				}
				md.schema[i] = se
			}
		case fid == 4 && ft == 9:
			cnt, _, lerr := r.readListHeader()
			if lerr != nil {
				return nil, lerr
			}
			md.rowGroups = make([]rowGroupMeta, cnt)
			for i := 0; i < cnt; i++ {
				rg, gerr := parseRowGroup(r)
				if gerr != nil {
					return nil, gerr
				}
				md.rowGroups[i] = rg
			}
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return nil, err
		}
	}
	buildSchemaLeaves(md)
	return md, nil
}

func parseSchemaElement(r *thriftReader) (schemaElement, error) {
	var se schemaElement
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return se, err
		}
		if stop {
			return se, nil
		}
		last = fid
		switch {
		case fid == 1 && ft == 5:
			se.physType, err = r.readZigZag32()
			se.hasType = true
		case fid == 2 && ft == 5:
			se.typeLength, err = r.readZigZag32()
		case fid == 3 && ft == 5:
			se.repetitionType, err = r.readZigZag32()
			se.hasRepetition = true
		case fid == 4 && ft == 8:
			se.name, err = r.readString()
		case fid == 5 && ft == 5:
			se.numChildren, err = r.readZigZag32()
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return se, err
		}
	}
}

func parseRowGroup(r *thriftReader) (rowGroupMeta, error) {
	var rg rowGroupMeta
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return rg, err
		}
		if stop {
			return rg, nil
		}
		last = fid
		switch {
		case fid == 1 && ft == 9:
			cnt, _, lerr := r.readListHeader()
			if lerr != nil {
				return rg, lerr
			}
			rg.columns = make([]columnChunkMeta, cnt)
			for i := 0; i < cnt; i++ {
				cc, cerr := parseColumnChunk(r)
				if cerr != nil {
					return rg, cerr
				}
				rg.columns[i] = cc
			}
		case fid == 3 && ft == 6:
			rg.numRows, err = r.readZigZag64()
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return rg, err
		}
	}
}

func parseColumnChunk(r *thriftReader) (columnChunkMeta, error) {
	var cc columnChunkMeta
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return cc, err
		}
		if stop {
			return cc, nil
		}
		last = fid
		switch {
		case fid == 3 && ft == 12:
			err = parseColumnMetaData(r, &cc)
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return cc, err
		}
	}
}

func parseColumnMetaData(r *thriftReader, cc *columnChunkMeta) error {
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return err
		}
		if stop {
			return nil
		}
		last = fid
		switch {
		case fid == 4 && ft == 5:
			cc.codec, err = r.readZigZag32()
		case fid == 5 && ft == 6:
			cc.numValues, err = r.readZigZag64()
		case fid == 7 && ft == 6:
			cc.totalCompressedSize, err = r.readZigZag64()
		case fid == 9 && ft == 6:
			cc.dataPageOffset, err = r.readZigZag64()
		case fid == 11 && ft == 6:
			cc.dictionaryPageOffset, err = r.readZigZag64()
			cc.hasDictionaryOffset = true
		case fid == 12 && ft == 12:
			cc.stats, err = parseStatistics(r)
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return err
		}
	}
}

func parseStatistics(r *thriftReader) (statistics, error) {
	var st statistics
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return st, err
		}
		if stop {
			st.hasMinMax = len(st.effectiveMin()) > 0 || len(st.effectiveMax()) > 0
			return st, nil
		}
		last = fid
		switch {
		case fid == 1 && ft == 8:
			st.maxDeprecated, err = r.readBytes()
		case fid == 2 && ft == 8:
			st.minDeprecated, err = r.readBytes()
		case fid == 5 && ft == 8:
			st.maxValue, err = r.readBytes()
		case fid == 6 && ft == 8:
			st.minValue, err = r.readBytes()
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return st, err
		}
	}
}

func buildSchemaLeaves(md *fileMetaData) {
	if len(md.schema) == 0 {
		return
	}
	idx := 1 // skip root group at index 0
	rootChildren := int(md.schema[0].numChildren)
	var walk func(n int, path []string, def, rep int)
	walk = func(n int, path []string, def, rep int) {
		for c := 0; c < n && idx < len(md.schema); c++ {
			se := md.schema[idx]
			idx++
			d, rp := def, rep
			if se.hasRepetition {
				switch se.repetitionType {
				case repOptional:
					d++
				case repRepeated:
					d++
					rp++
				}
			}
			curPath := append(append([]string(nil), path...), se.name)
			if se.numChildren > 0 && !se.hasType {
				walk(int(se.numChildren), curPath, d, rp)
			} else {
				leafIdx := len(md.leaves)
				joined := strings.Join(curPath, ".")
				md.leaves = append(md.leaves, leafColumn{
					index:      leafIdx,
					path:       joined,
					physType:   se.physType,
					typeLength: se.typeLength,
					maxDef:     d,
					maxRep:     rp,
				})
				md.leafByPath[joined] = leafIdx
			}
		}
	}
	walk(rootChildren, nil, 0, 0)
}

func parsePageHeader(buf []byte, offset int) (pageHeader, int, error) {
	r := &thriftReader{buf: buf[offset:]}
	var ph pageHeader
	ph.v2IsCompressed = true
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return ph, 0, err
		}
		if stop {
			return ph, r.pos, nil
		}
		last = fid
		switch {
		case fid == 1 && ft == 5:
			ph.pageType, err = r.readZigZag32()
		case fid == 2 && ft == 5:
			ph.uncompressedPageSize, err = r.readZigZag32()
		case fid == 3 && ft == 5:
			ph.compressedPageSize, err = r.readZigZag32()
		case fid == 5 && ft == 12:
			err = parseDataPageHeader(r, &ph)
		case fid == 7 && ft == 12:
			err = parseDictPageHeader(r, &ph)
		case fid == 8 && ft == 12:
			ph.isV2 = true
			err = parseDataPageHeaderV2(r, &ph)
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return ph, 0, err
		}
	}
}

func parseDataPageHeader(r *thriftReader, ph *pageHeader) error {
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return err
		}
		if stop {
			return nil
		}
		last = fid
		switch {
		case fid == 1 && ft == 5:
			ph.numValues, err = r.readZigZag32()
		case fid == 2 && ft == 5:
			ph.encoding, err = r.readZigZag32()
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return err
		}
	}
}

func parseDictPageHeader(r *thriftReader, ph *pageHeader) error {
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return err
		}
		if stop {
			return nil
		}
		last = fid
		switch {
		case fid == 1 && ft == 5:
			ph.dictNumValues, err = r.readZigZag32()
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return err
		}
	}
}

func parseDataPageHeaderV2(r *thriftReader, ph *pageHeader) error {
	var last int16
	for {
		fid, ft, stop, err := r.readFieldHeader(last)
		if err != nil {
			return err
		}
		if stop {
			return nil
		}
		last = fid
		switch {
		case fid == 1 && ft == 5:
			ph.numValues, err = r.readZigZag32()
		case fid == 4 && ft == 5:
			ph.encoding, err = r.readZigZag32()
		case fid == 5 && ft == 5:
			ph.v2DefByteLen, err = r.readZigZag32()
		case fid == 6 && ft == 5:
			ph.v2RepByteLen, err = r.readZigZag32()
		case fid == 7 && (ft == 1 || ft == 2):
			ph.v2IsCompressed = (ft == 1)
		default:
			err = r.skipValue(ft, 0)
		}
		if err != nil {
			return err
		}
	}
}

func zoneMapOverlapsRange(st statistics, loKey, hiKeyExclusive []byte) bool {
	if !st.hasMinMax {
		return true
	}
	minB := st.effectiveMin()
	maxB := st.effectiveMax()
	if len(loKey) > 0 && len(maxB) > 0 && bytes.Compare(maxB, loKey) < 0 {
		return false
	}
	if len(hiKeyExclusive) > 0 && len(minB) > 0 && bytes.Compare(minB, hiKeyExclusive) >= 0 {
		return false
	}
	return true
}

var (
	zstdOnce sync.Once
	zstdDec  *zstd.Decoder
)

func getZstdDecoder() *zstd.Decoder {
	zstdOnce.Do(func() {
		dec, err := zstd.NewReader(nil, zstd.WithDecoderConcurrency(0))
		if err != nil {
			panic(err)
		}
		zstdDec = dec
	})
	return zstdDec
}

func decompressBytes(codec int32, src []byte, uncompLen int) ([]byte, error) {
	switch codec {
	case codecUncompressed:
		return src, nil
	case codecZstd:
		dst := make([]byte, 0, max(uncompLen, len(src)))
		return getZstdDecoder().DecodeAll(src, dst)
	case codecSnappy:
		return snappy.Decode(nil, src)
	case codecGzip:
		gr, err := gzip.NewReader(bytes.NewReader(src))
		if err != nil {
			return nil, err
		}
		defer func() { _ = gr.Close() }()
		return io.ReadAll(gr)
	case codecLZ4Raw:
		return decodeLZ4RawBlock(src, uncompLen)
	default:
		return nil, fmt.Errorf("unsupported parquet codec %d", codec)
	}
}

func decodeLZ4RawBlock(src []byte, uncompLen int) ([]byte, error) {
	dst := make([]byte, 0, max(uncompLen, len(src)*2))
	i := 0
	for i < len(src) {
		token := src[i]
		i++
		litLen := int(token >> 4)
		if litLen == 15 {
			for i < len(src) {
				b := src[i]
				i++
				litLen += int(b)
				if b != 255 {
					break
				}
			}
		}
		if i+litLen > len(src) {
			return nil, fmt.Errorf("lz4_raw literal overrun")
		}
		dst = append(dst, src[i:i+litLen]...)
		i += litLen
		if i >= len(src) {
			break
		}
		if i+2 > len(src) {
			return nil, fmt.Errorf("lz4_raw offset EOF")
		}
		offset := int(src[i]) | (int(src[i+1]) << 8)
		i += 2
		if offset <= 0 || offset > len(dst) {
			return nil, fmt.Errorf("lz4_raw invalid match offset %d", offset)
		}
		matchLen := int(token&0x0f) + 4
		if matchLen == 19 {
			for i < len(src) {
				b := src[i]
				i++
				matchLen += int(b)
				if b != 255 {
					break
				}
			}
		}
		start := len(dst) - offset
		for m := 0; m < matchLen; m++ {
			dst = append(dst, dst[start+m])
		}
	}
	return dst, nil
}

func decodeRLEBitPacked(buf []byte, bitWidth, count int) ([]uint32, error) {
	out := make([]uint32, count)
	if count == 0 || bitWidth == 0 {
		return out, nil
	}
	pos := 0
	produced := 0
	byteWidth := (bitWidth + 7) / 8
	mask := uint64((1 << uint(bitWidth)) - 1)
	if bitWidth == 32 {
		mask = 0xFFFFFFFF
	}

	for produced < count && pos < len(buf) {
		var hdr uint64
		var shift uint
		for {
			if pos >= len(buf) {
				return out, fmt.Errorf("RLE header EOF")
			}
			b := buf[pos]
			pos++
			hdr |= uint64(b&0x7f) << shift
			if (b & 0x80) == 0 {
				break
			}
			shift += 7
		}
		if (hdr & 1) == 0 {
			runLen := int(hdr >> 1)
			if pos+byteWidth > len(buf) {
				return out, fmt.Errorf("RLE value EOF")
			}
			var val uint32
			for b := 0; b < byteWidth; b++ {
				val |= uint32(buf[pos+b]) << uint(8*b)
			}
			pos += byteWidth
			end := min(produced+runLen, count)
			for produced < end {
				out[produced] = val
				produced++
			}
		} else {
			numGroups := int(hdr >> 1)
			totalVals := numGroups * 8
			totalBytes := numGroups * bitWidth
			availBytes := min(totalBytes, len(buf)-pos)
			packSlice := buf[pos : pos+availBytes]
			pos += availBytes

			toRead := min(totalVals, count-produced)
			bitPos := 0
			for v := 0; v < toRead; v++ {
				byteIdx := bitPos >> 3
				bitOff := uint(bitPos & 7)
				var acc uint64
				for k := 0; k < 8 && byteIdx+k < len(packSlice); k++ {
					acc |= uint64(packSlice[byteIdx+k]) << uint(8*k)
				}
				out[produced] = uint32((acc >> bitOff) & mask)
				produced++
				bitPos += bitWidth
			}
		}
	}
	return out, nil
}

func decodePlainByteArray(buf []byte, count int) ([][]byte, error) {
	out := make([][]byte, count)
	pos := 0
	for i := 0; i < count; i++ {
		if pos+4 > len(buf) {
			return nil, fmt.Errorf("plain byte_array len EOF at %d/%d", i, count)
		}
		ln := int(binary.LittleEndian.Uint32(buf[pos : pos+4]))
		pos += 4
		if ln < 0 || pos+ln > len(buf) {
			return nil, fmt.Errorf("plain byte_array payload len %d out of bounds", ln)
		}
		b := make([]byte, ln)
		copy(b, buf[pos:pos+ln])
		out[i] = b
		pos += ln
	}
	return out, nil
}

func decodePlainFixedBytes(buf []byte, count, fixedLen int) ([][]byte, error) {
	if fixedLen < 0 || count*fixedLen > len(buf) {
		return nil, fmt.Errorf("plain fixed_len_byte_array EOF")
	}
	out := make([][]byte, count)
	pos := 0
	for i := 0; i < count; i++ {
		b := make([]byte, fixedLen)
		copy(b, buf[pos:pos+fixedLen])
		out[i] = b
		pos += fixedLen
	}
	return out, nil
}

// decodeStringColumnChunk decodes a scalar BYTE_ARRAY/FIXED_LEN_BYTE_ARRAY
// Parquet ColumnChunk into a per-row slice of strings (empty string for NULL).
func decodeStringColumnChunk(leaf leafColumn, cc columnChunkMeta, raw []byte, numRows int) ([]string, error) {
	if leaf.maxRep > 0 {
		return nil, fmt.Errorf("col %s: repeated columns are not supported", leaf.path)
	}
	if leaf.physType != typeByteArray && leaf.physType != typeFixedLenByteArray {
		return nil, fmt.Errorf("col %s: expected byte array physical type, got %d", leaf.path, leaf.physType)
	}

	out := make([]string, 0, numRows)
	var dictBytes [][]byte

	pos := 0
	var totalValsSeen int64

	for pos < len(raw) && totalValsSeen < cc.numValues {
		ph, hdrLen, err := parsePageHeader(raw, pos)
		if err != nil {
			return nil, fmt.Errorf("col %s page header at %d: %w", leaf.path, pos, err)
		}
		pos += hdrLen
		compLen := int(ph.compressedPageSize)
		if compLen < 0 || pos+compLen > len(raw) {
			return nil, fmt.Errorf("col %s page payload %d exceeds chunk len %d at %d", leaf.path, compLen, len(raw), pos)
		}
		pagePayload := raw[pos : pos+compLen]
		pos += compLen

		if ph.pageType == pageDictionary {
			uncomp, err := decompressBytes(cc.codec, pagePayload, int(ph.uncompressedPageSize))
			if err != nil {
				return nil, fmt.Errorf("col %s dict decompress: %w", leaf.path, err)
			}
			dn := int(ph.dictNumValues)
			if leaf.physType == typeByteArray {
				dictBytes, err = decodePlainByteArray(uncomp, dn)
			} else {
				dictBytes, err = decodePlainFixedBytes(uncomp, dn, int(leaf.typeLength))
			}
			if err != nil {
				return nil, fmt.Errorf("col %s dict decode: %w", leaf.path, err)
			}
			continue
		}

		if ph.pageType != pageData && ph.pageType != pageDataV2 {
			continue
		}

		nVals := int(ph.numValues)
		totalValsSeen += int64(nVals)

		var defLevels []uint32
		var valBuf []byte

		if !ph.isV2 {
			uncomp, err := decompressBytes(cc.codec, pagePayload, int(ph.uncompressedPageSize))
			if err != nil {
				return nil, fmt.Errorf("col %s page decompress: %w", leaf.path, err)
			}
			p := 0
			if leaf.maxDef > 0 {
				if p+4 > len(uncomp) {
					return nil, fmt.Errorf("col %s def len EOF", leaf.path)
				}
				dLen := int(binary.LittleEndian.Uint32(uncomp[p : p+4]))
				p += 4
				if p+dLen > len(uncomp) {
					return nil, fmt.Errorf("col %s def payload EOF", leaf.path)
				}
				bw := bits.Len(uint(leaf.maxDef))
				defLevels, err = decodeRLEBitPacked(uncomp[p:p+dLen], bw, nVals)
				if err != nil {
					return nil, err
				}
				p += dLen
			}
			valBuf = uncomp[p:]
		} else {
			rLen := int(ph.v2RepByteLen)
			dLen := int(ph.v2DefByteLen)
			if rLen+dLen > len(pagePayload) {
				return nil, fmt.Errorf("col %s v2 rep+def overrun", leaf.path)
			}
			if leaf.maxDef > 0 && dLen > 0 {
				bw := bits.Len(uint(leaf.maxDef))
				defLevels, err = decodeRLEBitPacked(pagePayload[rLen:rLen+dLen], bw, nVals)
				if err != nil {
					return nil, err
				}
			}
			rem := pagePayload[rLen+dLen:]
			if ph.v2IsCompressed && cc.codec != codecUncompressed && len(rem) > 0 {
				uncompValLen := int(ph.uncompressedPageSize) - rLen - dLen
				valBuf, err = decompressBytes(cc.codec, rem, uncompValLen)
				if err != nil {
					return nil, fmt.Errorf("col %s v2 decompress: %w", leaf.path, err)
				}
			} else {
				valBuf = rem
			}
		}

		nonNullCount := nVals
		if leaf.maxDef > 0 {
			nonNullCount = 0
			md := uint32(leaf.maxDef)
			for _, dl := range defLevels {
				if dl == md {
					nonNullCount++
				}
			}
		}

		var pageBytes [][]byte
		if nonNullCount > 0 {
			switch ph.encoding {
			case encPlainDictionary, encRLEDictionary:
				if len(valBuf) == 0 {
					return nil, fmt.Errorf("col %s empty dict index buffer for %d non-nulls", leaf.path, nonNullCount)
				}
				bw := int(valBuf[0])
				idxs, err := decodeRLEBitPacked(valBuf[1:], bw, nonNullCount)
				if err != nil {
					return nil, fmt.Errorf("col %s dict rle: %w", leaf.path, err)
				}
				pageBytes = make([][]byte, nonNullCount)
				for i, ix := range idxs {
					if int(ix) >= len(dictBytes) {
						return nil, fmt.Errorf("col %s dict idx %d >= %d", leaf.path, ix, len(dictBytes))
					}
					pageBytes[i] = dictBytes[ix]
				}
			case encPlain:
				if leaf.physType == typeByteArray {
					pageBytes, err = decodePlainByteArray(valBuf, nonNullCount)
				} else {
					pageBytes, err = decodePlainFixedBytes(valBuf, nonNullCount, int(leaf.typeLength))
				}
				if err != nil {
					return nil, fmt.Errorf("col %s plain decode: %w", leaf.path, err)
				}
			default:
				return nil, fmt.Errorf("col %s unsupported page encoding %d", leaf.path, ph.encoding)
			}
		}

		valIdx := 0
		maxDef := uint32(leaf.maxDef)
		for i := 0; i < nVals; i++ {
			isPresent := leaf.maxDef == 0 || defLevels[i] == maxDef
			if isPresent {
				out = append(out, string(pageBytes[valIdx]))
				valIdx++
			} else {
				out = append(out, "")
			}
		}
	}

	return out, nil
}
