/*
 * elmodem-drvinst: install the El-Modem virtual COM driver without a project signing key.
 *
 * Copyright (C) 2026 Don Fanning
 * SPDX-License-Identifier: AGPL-3.0-or-later
 *
 * The driver package ships unsigned. At install time this program signs it for this machine only,
 * the way Zadig/libwdi does (prior art: libwdi pki.c; this is an independent implementation against
 * the same documented Win32 APIs):
 *
 *   1. create a fresh RSA-3072 key (CNG machine key, non-exportable) and a self-signed code-signing
 *      certificate whose subject names a fresh install GUID;
 *   2. build the catalog the INF names over the INF and the files it lists, and sign it;
 *   3. delete the private key and prove it is gone, so the certificate can never sign anything else;
 *   4. trust the certificate in LocalMachine Root and TrustedPublisher and read the trust back;
 *   5. stage the package in the driver store and create the root-enumerated COM ports, each with its
 *      own ElModemPipeName written BEFORE the device first starts;
 *   6. record what was installed in HKLM\SOFTWARE\El-Modem\Driver, so remove undoes exactly that.
 *
 * install and remove also retire what El-Modem 0.5.0-rc1 left: its test-signing certificate (see legacy_certs)
 * and its driver package. rc1's port is kept and moved to the new package, so it keeps its COM number.
 *
 * Commands:  install [--package DIR] [--ports N] | add-port | remove-port [--pipe NAME] | remove | status
 *            (remove-port --pipe takes away exactly that port: setup's rollback of a port it created)
 * Exit codes: 0 ok, 1 failed, 2 usage, 3 ok but Windows asks for a reboot.
 */
#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <wincrypt.h>
#include <ncrypt.h>
#include <mscat.h>
#include <setupapi.h>
#include <newdev.h>
#include <cfgmgr32.h>
#include <devguid.h>
#include <msports.h>
#include <shlobj.h>
#include <objbase.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

#define HWID L"UMDF\\VirtualSerial2um"
#define PIPE_BASE L"ElModemSerial"
#define REG_RECORD L"SOFTWARE\\El-Modem\\Driver"
#define MAX_PORTS 16

/* ---- mssign32 SignerSignEx: documented, but not declared in the SDK headers ---- */
typedef struct { DWORD cbSize; LPCWSTR pwszFileName; HANDLE hFile; } SIGNER_FILE_INFO;
typedef struct { DWORD cbSize; DWORD *pdwIndex; DWORD dwSubjectChoice; union { SIGNER_FILE_INFO *pSignerFileInfo; void *pSignerBlobInfo; }; } SIGNER_SUBJECT_INFO;
typedef struct { DWORD cbSize; PCCERT_CONTEXT pSigningCert; DWORD dwCertPolicy; HCERTSTORE hCertStore; } SIGNER_CERT_STORE_INFO;
typedef struct { DWORD cbSize; DWORD dwCertChoice; union { LPCWSTR pwszSpcFile; SIGNER_CERT_STORE_INFO *pCertStoreInfo; void *pSpcChainInfo; }; HWND hwnd; } SIGNER_CERT;
typedef struct { DWORD cbSize; BOOL fCommercial; BOOL fIndividual; LPCWSTR pwszName; LPCWSTR pwszInfo; } SIGNER_ATTR_AUTHCODE;
typedef struct { DWORD cbSize; ALG_ID algidHash; DWORD dwAttrChoice; union { SIGNER_ATTR_AUTHCODE *pAttrAuthcode; }; PCRYPT_ATTRIBUTES psAuthenticated; PCRYPT_ATTRIBUTES psUnauthenticated; } SIGNER_SIGNATURE_INFO;
typedef struct { DWORD cbSize; DWORD cbBlob; BYTE *pbBlob; } SIGNER_CONTEXT;
#define SIGNER_SUBJECT_FILE 1
#define SIGNER_CERT_STORE 2
#define SIGNER_CERT_POLICY_CHAIN 2
#define SIGNER_NO_ATTR 0
typedef HRESULT (WINAPI *PFN_SignerSignEx)(DWORD, SIGNER_SUBJECT_INFO *, SIGNER_CERT *, SIGNER_SIGNATURE_INFO *,
                                           void *, LPCWSTR, PCRYPT_ATTRIBUTES, void *, SIGNER_CONTEXT **);
typedef HRESULT (WINAPI *PFN_SignerFreeSignerContext)(SIGNER_CONTEXT *);
/* Exported by wintrust and documented, but mscat.h declares it only under some SDK configurations. */
LPWSTR WINAPI CryptCATCDFEnumMembersByCDFTagEx(CRYPTCATCDF *, LPWSTR, PFN_CDF_PARSE_ERROR_CALLBACK, CRYPTCATMEMBER **, BOOL, LPVOID);

static void say(const wchar_t *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fwprintf(stderr, L"[drvinst] "); vfwprintf(stderr, fmt, ap); fwprintf(stderr, L"\n");
    va_end(ap);
}
static int fail(const wchar_t *what, DWORD err) {
    wchar_t msg[512] = L"";
    FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, err, 0, msg, 512, NULL);
    for (size_t n = wcslen(msg); n && (msg[n - 1] == L'\r' || msg[n - 1] == L'\n'); ) msg[--n] = 0;
    say(L"FAILED: %ls (0x%08lX %ls)", what, err, msg);
    return 1;
}

static BOOL is_elevated(void) {
    HANDLE tok; TOKEN_ELEVATION e = {0}; DWORD n;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return FALSE;
    BOOL ok = GetTokenInformation(tok, TokenElevation, &e, sizeof e, &n);
    CloseHandle(tok);
    return ok && e.TokenIsElevated;
}

static void hex(const BYTE *p, DWORD n, wchar_t *out) {
    for (DWORD i = 0; i < n; i++) swprintf(out + 2 * i, 3, L"%02X", p[i]);
    out[2 * n] = 0;
}
static BOOL unhex(const wchar_t *s, BYTE *out, DWORD n) {
    if (wcslen(s) != 2 * n) return FALSE;
    for (DWORD i = 0; i < n; i++) { unsigned v; if (swscanf(s + 2 * i, L"%2x", &v) != 1) return FALSE; out[i] = (BYTE)v; }
    return TRUE;
}

/* ===================================================== record ===================================================== */

typedef struct { wchar_t thumbprint[41]; wchar_t oem_inf[MAX_PATH]; } RECORD;

static BOOL record_read(RECORD *r) {
    DWORD n;
    memset(r, 0, sizeof *r);
    n = sizeof r->thumbprint;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, REG_RECORD, L"Thumbprint", RRF_RT_REG_SZ, NULL, r->thumbprint, &n)) r->thumbprint[0] = 0;
    n = sizeof r->oem_inf;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, REG_RECORD, L"OemInf", RRF_RT_REG_SZ, NULL, r->oem_inf, &n)) r->oem_inf[0] = 0;
    return r->thumbprint[0] || r->oem_inf[0];
}
static DWORD record_write(const RECORD *r, const wchar_t *subject) {
    HKEY k; DWORD e = RegCreateKeyExW(HKEY_LOCAL_MACHINE, REG_RECORD, 0, NULL, 0, KEY_SET_VALUE, NULL, &k, NULL);
    if (e) return e;
    e = RegSetValueExW(k, L"Thumbprint", 0, REG_SZ, (const BYTE *)r->thumbprint, (DWORD)(wcslen(r->thumbprint) + 1) * 2);
    if (!e) e = RegSetValueExW(k, L"OemInf", 0, REG_SZ, (const BYTE *)r->oem_inf, (DWORD)(wcslen(r->oem_inf) + 1) * 2);
    if (!e && subject) e = RegSetValueExW(k, L"Subject", 0, REG_SZ, (const BYTE *)subject, (DWORD)(wcslen(subject) + 1) * 2);
    RegCloseKey(k);
    return e;
}

/* ===================================================== certificate ===================================================== */

/* Remove one certificate (by SHA-1 thumbprint) from LocalMachine\<store>; nothing else is touched. */
static BOOL store_has(const wchar_t *store_name, const BYTE sha1[20]) {
    HCERTSTORE s = CertOpenStore(CERT_STORE_PROV_SYSTEM_W, 0, 0,
                                 CERT_SYSTEM_STORE_LOCAL_MACHINE | CERT_STORE_READONLY_FLAG | CERT_STORE_OPEN_EXISTING_FLAG, store_name);
    if (!s) return FALSE;
    CRYPT_HASH_BLOB b = {20, (BYTE *)sha1};
    PCCERT_CONTEXT c = CertFindCertificateInStore(s, X509_ASN_ENCODING, 0, CERT_FIND_SHA1_HASH, &b, NULL);
    if (c) CertFreeCertificateContext(c);
    CertCloseStore(s, 0);
    return c != NULL;
}
static DWORD store_remove(const wchar_t *store_name, const BYTE sha1[20]) {
    HCERTSTORE s = CertOpenStore(CERT_STORE_PROV_SYSTEM_W, 0, 0, CERT_SYSTEM_STORE_LOCAL_MACHINE, store_name);
    if (!s) return GetLastError();
    CRYPT_HASH_BLOB b = {20, (BYTE *)sha1};
    PCCERT_CONTEXT c = CertFindCertificateInStore(s, X509_ASN_ENCODING, 0, CERT_FIND_SHA1_HASH, &b, NULL);
    DWORD e = 0;
    if (c && !CertDeleteCertificateFromStore(c)) e = GetLastError();   /* frees c */
    CertCloseStore(s, 0);
    return e;
}
static DWORD store_add(const wchar_t *store_name, PCCERT_CONTEXT cert) {
    HCERTSTORE s = CertOpenStore(CERT_STORE_PROV_SYSTEM_W, 0, 0, CERT_SYSTEM_STORE_LOCAL_MACHINE, store_name);
    if (!s) return GetLastError();
    /* Add the encoded certificate only: no properties (key provider info) travel into the trust store. */
    DWORD e = CertAddEncodedCertificateToStore(s, X509_ASN_ENCODING, cert->pbCertEncoded, cert->cbCertEncoded,
                                               CERT_STORE_ADD_REPLACE_EXISTING, NULL) ? 0 : GetLastError();
    CertCloseStore(s, 0);
    return e;
}

/* El-Modem 0.5.0-rc1 trusted a project test-signing certificate made by build_driver_cert.ps1. Its private key
 * lived on a build machine, so while it stays trusted this machine accepts anything signed with it. It is
 * recognised by its exact self-signed subject (its thumbprint differs per build): CN "El-Modem Test Signing",
 * O "El-Modem Project", issuer = subject. remove = FALSE only counts. Returns the number found (or removed),
 * or -1 if a store could not be opened or a delete failed. */
#define LEGACY_CN L"El-Modem Test Signing"
#define LEGACY_O  L"El-Modem Project"
static BOOL is_legacy_cert(PCCERT_CONTEXT c) {
    wchar_t cn[128], o[128];
    if (!CertCompareCertificateName(X509_ASN_ENCODING, &c->pCertInfo->Subject, &c->pCertInfo->Issuer)) return FALSE;
    CertGetNameStringW(c, CERT_NAME_ATTR_TYPE, 0, (void *)szOID_COMMON_NAME, cn, 128);
    CertGetNameStringW(c, CERT_NAME_ATTR_TYPE, 0, (void *)szOID_ORGANIZATION_NAME, o, 128);
    return !wcscmp(cn, LEGACY_CN) && !wcscmp(o, LEGACY_O);
}
static int legacy_certs(BOOL remove) {
    static const wchar_t *stores[] = {L"Root", L"TrustedPublisher"};
    int found = 0;
    for (int i = 0; i < 2; i++) {
        HCERTSTORE s = CertOpenStore(CERT_STORE_PROV_SYSTEM_W, 0, 0, CERT_SYSTEM_STORE_LOCAL_MACHINE |
                                     (remove ? 0 : CERT_STORE_READONLY_FLAG) | CERT_STORE_OPEN_EXISTING_FLAG, stores[i]);
        if (!s) return -1;
        PCCERT_CONTEXT c = NULL;
        while ((c = CertEnumCertificatesInStore(s, c)) != NULL) {
            if (!is_legacy_cert(c)) continue;
            found++;
            if (!remove) continue;
            BYTE sha1[20]; DWORD n = 20; wchar_t tp[41] = L"?";
            if (CertGetCertificateContextProperty(c, CERT_SHA1_HASH_PROP_ID, sha1, &n)) hex(sha1, 20, tp);
            /* Deleting frees the context it is given: delete a duplicate so the enumeration can go on. */
            if (!CertDeleteCertificateFromStore(CertDuplicateCertificateContext(c))) {
                say(L"FAILED to remove the rc1 test-signing certificate %ls from %ls (0x%08lX)", tp, stores[i], GetLastError());
                CertFreeCertificateContext(c); CertCloseStore(s, 0); return -1;
            }
            say(L"removed the rc1 test-signing certificate %ls from %ls", tp, stores[i]);
        }
        CertCloseStore(s, 0);
    }
    return found;
}

typedef struct {
    NCRYPT_PROV_HANDLE prov;
    NCRYPT_KEY_HANDLE key;
    wchar_t key_name[96];
    PCCERT_CONTEXT cert;
    wchar_t subject[128];
    BYTE sha1[20];
    wchar_t thumbprint[41];
} SIGNER;

/* Delete the private key. Idempotent; returns 0 only once the key provably no longer exists. */
static DWORD signer_delete_key(SIGNER *g) {
    if (!g->prov) return 0;
    if (g->key) { SECURITY_STATUS st = NCryptDeleteKey(g->key, 0); g->key = 0; if (st) return (DWORD)st; }
    NCRYPT_KEY_HANDLE k = 0;
    SECURITY_STATUS st = NCryptOpenKey(g->prov, &k, g->key_name, 0, NCRYPT_MACHINE_KEY_FLAG);
    if (st == ERROR_SUCCESS) {                       /* still there: delete it by name */
        st = NCryptDeleteKey(k, 0);
        if (st) return (DWORD)st;
        st = NCryptOpenKey(g->prov, &k, g->key_name, 0, NCRYPT_MACHINE_KEY_FLAG);
        if (st == ERROR_SUCCESS) { NCryptFreeObject(k); return (DWORD)NTE_EXISTS; }
    }
    /* Only "no such key" proves deletion; any other failure (access, provider) proves nothing. */
    return st == NTE_BAD_KEYSET ? 0 : (DWORD)st;
}
static void signer_free(SIGNER *g) {
    signer_delete_key(g);
    if (g->cert) CertFreeCertificateContext(g->cert);
    if (g->prov) NCryptFreeObject(g->prov);
    memset(g, 0, sizeof *g);
}

static DWORD signer_create(SIGNER *g) {
    GUID id; wchar_t guid[40];
    memset(g, 0, sizeof *g);
    if (FAILED(CoCreateGuid(&id))) return ERROR_GEN_FAILURE;
    StringFromGUID2(&id, guid, 40);
    guid[37] = 0;                                    /* strip braces */
    swprintf(g->subject, 128, L"CN=El-Modem local driver %ls", guid + 1);
    swprintf(g->key_name, 96, L"El-Modem drvinst %ls", guid + 1);

    SECURITY_STATUS st = NCryptOpenStorageProvider(&g->prov, MS_KEY_STORAGE_PROVIDER, 0);
    if (st) return (DWORD)st;
    st = NCryptCreatePersistedKey(g->prov, &g->key, BCRYPT_RSA_ALGORITHM, g->key_name, 0, NCRYPT_MACHINE_KEY_FLAG);
    if (st) return (DWORD)st;
    DWORD bits = 3072, policy = 0;                    /* policy 0: the key can never be exported */
    st = NCryptSetProperty(g->key, NCRYPT_LENGTH_PROPERTY, (BYTE *)&bits, sizeof bits, 0);
    if (!st) st = NCryptSetProperty(g->key, NCRYPT_EXPORT_POLICY_PROPERTY, (BYTE *)&policy, sizeof policy, NCRYPT_PERSIST_FLAG);
    if (!st) st = NCryptFinalizeKey(g->key, 0);
    if (st) return (DWORD)st;

    BYTE name[512]; DWORD cb = sizeof name;
    if (!CertStrToNameW(X509_ASN_ENCODING, g->subject, CERT_X500_NAME_STR, NULL, name, &cb, NULL)) return GetLastError();
    CERT_NAME_BLOB nb = {cb, name};

    /* Extensions: EKU code signing only; key usage digital signature. */
    LPSTR eku_oid = szOID_PKIX_KP_CODE_SIGNING;
    CERT_ENHKEY_USAGE eku = {1, &eku_oid};
    BYTE eku_enc[64]; DWORD eku_cb = sizeof eku_enc;
    if (!CryptEncodeObject(X509_ASN_ENCODING, X509_ENHANCED_KEY_USAGE, &eku, eku_enc, &eku_cb)) return GetLastError();
    BYTE ku_bits = CERT_DIGITAL_SIGNATURE_KEY_USAGE;
    CRYPT_BIT_BLOB ku = {1, &ku_bits, 7};
    BYTE ku_enc[16]; DWORD ku_cb = sizeof ku_enc;
    if (!CryptEncodeObject(X509_ASN_ENCODING, X509_KEY_USAGE, &ku, ku_enc, &ku_cb)) return GetLastError();
    CERT_EXTENSION ext[2] = {{szOID_ENHANCED_KEY_USAGE, FALSE, {eku_cb, eku_enc}},
                             {szOID_KEY_USAGE, TRUE, {ku_cb, ku_enc}}};
    CERT_EXTENSIONS exts = {2, ext};

    CRYPT_KEY_PROV_INFO kpi = {0};
    kpi.pwszContainerName = g->key_name;
    kpi.pwszProvName = MS_KEY_STORAGE_PROVIDER;
    kpi.dwFlags = NCRYPT_MACHINE_KEY_FLAG;
    kpi.dwKeySpec = CERT_NCRYPT_KEY_SPEC;
    CRYPT_ALGORITHM_IDENTIFIER alg = {szOID_RSA_SHA256RSA, {0, NULL}};
    SYSTEMTIME start, end; FILETIME ft; ULARGE_INTEGER u;
    GetSystemTimeAsFileTime(&ft);
    u.LowPart = ft.dwLowDateTime; u.HighPart = ft.dwHighDateTime;
    u.QuadPart -= 24ULL * 3600 * 10000000;           /* valid from a day ago: tolerate a skewed clock */
    ft.dwLowDateTime = u.LowPart; ft.dwHighDateTime = u.HighPart;
    FileTimeToSystemTime(&ft, &start);
    end = start; end.wYear += 10; if (end.wMonth == 2 && end.wDay == 29) end.wDay = 28;

    g->cert = CertCreateSelfSignCertificate(g->key, &nb, 0, &kpi, &alg, &start, &end, &exts);
    if (!g->cert) return GetLastError();
    cb = sizeof g->sha1;
    if (!CertGetCertificateContextProperty(g->cert, CERT_SHA1_HASH_PROP_ID, g->sha1, &cb)) return GetLastError();
    hex(g->sha1, 20, g->thumbprint);
    return 0;
}

static DWORD sign_file(SIGNER *g, const wchar_t *path) {
    HMODULE m = LoadLibraryExW(L"mssign32.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!m) return GetLastError();
    PFN_SignerSignEx sign = (PFN_SignerSignEx)GetProcAddress(m, "SignerSignEx");
    PFN_SignerFreeSignerContext freectx = (PFN_SignerFreeSignerContext)GetProcAddress(m, "SignerFreeSignerContext");
    if (!sign || !freectx) { FreeLibrary(m); return ERROR_PROC_NOT_FOUND; }
    DWORD index = 0;
    SIGNER_FILE_INFO fi = {sizeof fi, path, NULL};
    SIGNER_SUBJECT_INFO si = {sizeof si, &index, SIGNER_SUBJECT_FILE, {.pSignerFileInfo = &fi}};
    SIGNER_CERT_STORE_INFO csi = {sizeof csi, g->cert, SIGNER_CERT_POLICY_CHAIN, NULL};
    SIGNER_CERT sc = {sizeof sc, SIGNER_CERT_STORE, {.pCertStoreInfo = &csi}, NULL};
    SIGNER_SIGNATURE_INFO sig = {sizeof sig, CALG_SHA_256, SIGNER_NO_ATTR, {NULL}, NULL, NULL};
    SIGNER_CONTEXT *ctx = NULL;
    HRESULT hr = sign(0, &si, &sc, &sig, NULL, NULL, NULL, NULL, &ctx);
    if (ctx) freectx(ctx);
    FreeLibrary(m);
    return SUCCEEDED(hr) ? 0 : (DWORD)hr;
}

/* ===================================================== catalog ===================================================== */

typedef struct {
    wchar_t dir[MAX_PATH];         /* package directory (a private staging copy) */
    wchar_t inf[MAX_PATH];         /* full path of the INF */
    wchar_t cat_name[MAX_PATH];    /* CatalogFile= from the INF */
    wchar_t files[16][MAX_PATH];   /* file names the catalog covers: the INF plus [SourceDisksFiles] */
    int nfiles;
} PACKAGE;

static void inf_catalog_name(HINF h, wchar_t *out) {
    INFCONTEXT c; out[0] = 0;
    if (SetupFindFirstLineW(h, L"Version", L"CatalogFile.NTamd64", &c) || SetupFindFirstLineW(h, L"Version", L"CatalogFile", &c))
        SetupGetStringFieldW(&c, 1, out, MAX_PATH, NULL);
}
static void inf_add_files(HINF h, const wchar_t *section, PACKAGE *p) {
    INFCONTEXT c;
    if (!SetupFindFirstLineW(h, section, NULL, &c)) return;
    do {
        wchar_t name[MAX_PATH];
        if (!SetupGetStringFieldW(&c, 0, name, MAX_PATH, NULL)) continue;
        BOOL dup = FALSE;
        for (int i = 0; i < p->nfiles; i++) if (!_wcsicmp(p->files[i], name)) dup = TRUE;
        if (!dup && p->nfiles < 16) wcscpy(p->files[p->nfiles++], name);
    } while (SetupFindNextLine(&c, &c));
}

static DWORD package_open(const wchar_t *src_dir, const wchar_t *stage_dir, PACKAGE *p) {
    WIN32_FIND_DATAW fd; wchar_t pat[MAX_PATH], from[MAX_PATH], to[MAX_PATH];
    memset(p, 0, sizeof *p);
    wcscpy(p->dir, stage_dir);
    swprintf(pat, MAX_PATH, L"%ls\\*.inf", src_dir);
    HANDLE f = FindFirstFileW(pat, &fd);
    if (f == INVALID_HANDLE_VALUE) return ERROR_FILE_NOT_FOUND;
    FindClose(f);
    swprintf(from, MAX_PATH, L"%ls\\%ls", src_dir, fd.cFileName);
    swprintf(p->inf, MAX_PATH, L"%ls\\%ls", stage_dir, fd.cFileName);
    if (!CopyFileW(from, p->inf, FALSE)) return GetLastError();
    wcscpy(p->files[p->nfiles++], fd.cFileName);

    HINF h = SetupOpenInfFileW(p->inf, NULL, INF_STYLE_WIN4, NULL);
    if (h == INVALID_HANDLE_VALUE) return GetLastError();
    inf_catalog_name(h, p->cat_name);
    inf_add_files(h, L"SourceDisksFiles", p);
    inf_add_files(h, L"SourceDisksFiles.amd64", p);
    SetupCloseInfFile(h);
    if (!p->cat_name[0]) { say(L"the INF names no CatalogFile"); return ERROR_INVALID_DATA; }
    for (int i = 1; i < p->nfiles; i++) {
        swprintf(from, MAX_PATH, L"%ls\\%ls", src_dir, p->files[i]);
        swprintf(to, MAX_PATH, L"%ls\\%ls", stage_dir, p->files[i]);
        if (!CopyFileW(from, to, FALSE)) { say(L"package file missing: %ls", from); return GetLastError(); }
    }
    return 0;
}

static DWORD g_cdf_errors;
static void WINAPI cdf_error(DWORD area, DWORD err, WCHAR *line) {
    g_cdf_errors++;
    say(L"catalog definition error area %lu code 0x%08lX at: %ls", area, err, line ? line : L"?");
}

/* Build <cat_name> in the staging directory: SHA-256 catalog, Windows 10 x64 OS attribute on every member,
 * the hardware ID as a catalog attribute (what Inf2Cat /os:10_X64 records). */
static DWORD catalog_build(const PACKAGE *p) {
    wchar_t cdf[MAX_PATH];
    swprintf(cdf, MAX_PATH, L"%ls\\catalog.cdf", p->dir);
    for (const wchar_t *s = p->dir; *s; s++) if (*s > 0x7E) { say(L"staging path is not ASCII: %ls", p->dir); return ERROR_BAD_PATHNAME; }
    FILE *f = _wfopen(cdf, L"w");
    if (!f) return ERROR_CANNOT_MAKE;
    fprintf(f, "[CatalogHeader]\nName=%ls\nResultDir=%ls\nPublicVersion=0x0000001\nEncodingType=0x00010001\n"
               "CatalogVersion=2\nHashAlgorithms=SHA256\nPageHashes=false\n"
               "CATATTR1=0x10010001:OS:_v100_X64\nCATATTR2=0x10010001:HWID1:%ls\n[CatalogFiles]\n",
            p->cat_name, p->dir, L"umdf\\virtualserial2um");
    for (int i = 0; i < p->nfiles; i++) {
        fprintf(f, "<hash>%ls=%ls\\%ls\n", p->files[i], p->dir, p->files[i]);
        fprintf(f, "<hash>%lsATTR1=0x10010001:OSAttr:2:10.0\n", p->files[i]);
    }
    fclose(f);

    g_cdf_errors = 0;
    CRYPTCATCDF *h = CryptCATCDFOpen(cdf, cdf_error);
    if (!h) return GetLastError();
    CRYPTCATMEMBER *member = NULL; LPWSTR tag = NULL; int n = 0;
    while ((tag = CryptCATCDFEnumMembersByCDFTagEx(h, tag, cdf_error, &member, TRUE, NULL)) != NULL) n++;
    BOOL ok = CryptCATCDFClose(h);
    DeleteFileW(cdf);
    if (!ok) return GetLastError();
    if (g_cdf_errors || n != p->nfiles) { say(L"catalog has %d of %d members", n, p->nfiles); return ERROR_INVALID_DATA; }
    return 0;
}

/* ===================================================== devices ===================================================== */

typedef struct {
    wchar_t instance_id[MAX_DEVICE_ID_LEN];
    wchar_t port[32];
    wchar_t pipe[64];
    ULONG status, problem;
    BOOL present;
} PORT;

static BOOL is_ours(HDEVINFO set, SP_DEVINFO_DATA *d) {
    wchar_t ids[1024]; DWORD type;
    if (!SetupDiGetDeviceRegistryPropertyW(set, d, SPDRP_HARDWAREID, &type, (BYTE *)ids, sizeof ids - 4, NULL)) return FALSE;
    ids[1022] = ids[1023] = 0;
    for (wchar_t *s = ids; *s; s += wcslen(s) + 1) if (!_wcsicmp(s, HWID)) return TRUE;
    return FALSE;
}
static void reg_sz(HKEY k, const wchar_t *name, wchar_t *out, DWORD cch) {
    DWORD cb = cch * 2; out[0] = 0;
    if (RegGetValueW(k, NULL, name, RRF_RT_REG_SZ, NULL, out, &cb)) out[0] = 0;
}

/* Every El-Modem port node, present or not, with its port name, pipe name and PnP state. */
static int ports_list(PORT *out, int max) {
    HDEVINFO set = SetupDiGetClassDevsW(&GUID_DEVCLASS_PORTS, NULL, NULL, 0);
    if (set == INVALID_HANDLE_VALUE) return 0;
    int n = 0;
    SP_DEVINFO_DATA d = {sizeof d};
    for (DWORD i = 0; n < max && SetupDiEnumDeviceInfo(set, i, &d); i++) {
        if (!is_ours(set, &d)) continue;
        PORT *p = &out[n++];
        memset(p, 0, sizeof *p);
        SetupDiGetDeviceInstanceIdW(set, &d, p->instance_id, MAX_DEVICE_ID_LEN, NULL);
        HKEY k = SetupDiOpenDevRegKey(set, &d, DICS_FLAG_GLOBAL, 0, DIREG_DEV, KEY_READ);
        if (k != INVALID_HANDLE_VALUE) {
            reg_sz(k, L"PortName", p->port, 32);
            reg_sz(k, L"ElModemPipeName", p->pipe, 64);
            RegCloseKey(k);
        }
        if (!p->pipe[0]) wcscpy(p->pipe, PIPE_BASE);   /* the driver's default */
        p->present = CM_Get_DevNode_Status(&p->status, &p->problem, d.DevInst, 0) == CR_SUCCESS;
    }
    SetupDiDestroyDeviceInfoList(set);
    return n;
}

static int pipe_index(const wchar_t *pipe) {
    size_t b = wcslen(PIPE_BASE);
    if (_wcsnicmp(pipe, PIPE_BASE, b)) return 0;
    if (!pipe[b]) return 1;
    int v = _wtoi(pipe + b);
    return v >= 2 ? v : 0;
}

/* Create one root-enumerated port. The pipe name goes into Device Parameters after the node is registered
 * and before a driver is installed on it, i.e. before its first start (writing it after start is the
 * CM_PROB_FAILED_ADD / 0xC0000017 trap). The driver is chosen from the driver store. */
static DWORD port_create(const wchar_t *pipe, BOOL *reboot) {
    HDEVINFO set = SetupDiCreateDeviceInfoList(&GUID_DEVCLASS_PORTS, NULL);
    if (set == INVALID_HANDLE_VALUE) return GetLastError();
    SP_DEVINFO_DATA d = {sizeof d};
    DWORD e = 0;
    wchar_t hwids[64]; memset(hwids, 0, sizeof hwids); wcscpy(hwids, HWID);
    if (!SetupDiCreateDeviceInfoW(set, L"Ports", &GUID_DEVCLASS_PORTS, NULL, NULL, DICD_GENERATE_ID, &d)) { e = GetLastError(); goto out; }
    if (!SetupDiSetDeviceRegistryPropertyW(set, &d, SPDRP_HARDWAREID, (BYTE *)hwids, (DWORD)(wcslen(HWID) + 2) * 2)) { e = GetLastError(); goto out; }
    if (!SetupDiCallClassInstaller(DIF_REGISTERDEVICE, set, &d)) { e = GetLastError(); goto out; }
    HKEY k = SetupDiCreateDevRegKeyW(set, &d, DICS_FLAG_GLOBAL, 0, DIREG_DEV, NULL, NULL);
    if (k == INVALID_HANDLE_VALUE) { e = GetLastError(); goto undo; }
    e = RegSetValueExW(k, L"ElModemPipeName", 0, REG_SZ, (const BYTE *)pipe, (DWORD)(wcslen(pipe) + 1) * 2);
    RegCloseKey(k);
    if (e) goto undo;
    BOOL rb = FALSE;
    if (!DiInstallDevice(NULL, set, &d, NULL, 0, &rb)) { e = GetLastError(); goto undo; }
    if (rb) *reboot = TRUE;
    goto out;
undo:
    SetupDiCallClassInstaller(DIF_REMOVE, set, &d);
out:
    SetupDiDestroyDeviceInfoList(set);
    return e;
}

static DWORD port_remove(const wchar_t *instance_id, BOOL *reboot) {
    HDEVINFO set = SetupDiCreateDeviceInfoList(&GUID_DEVCLASS_PORTS, NULL);
    if (set == INVALID_HANDLE_VALUE) return GetLastError();
    SP_DEVINFO_DATA d = {sizeof d};
    DWORD e = 0;
    wchar_t port[32] = L"";
    if (!SetupDiOpenDeviceInfoW(set, instance_id, NULL, DIOD_INHERIT_CLASSDRVS, &d)) { e = GetLastError(); goto out; }
    HKEY k = SetupDiOpenDevRegKey(set, &d, DICS_FLAG_GLOBAL, 0, DIREG_DEV, KEY_READ);
    if (k != INVALID_HANDLE_VALUE) { reg_sz(k, L"PortName", port, 32); RegCloseKey(k); }
    BOOL rb = FALSE;
    if (!DiUninstallDevice(NULL, set, &d, 0, &rb)) { e = GetLastError(); goto out; }
    if (rb) *reboot = TRUE;
    /* Free the COM number so the next port can reuse it (the Ports class installer may already have). */
    if (!_wcsnicmp(port, L"COM", 3) && _wtoi(port + 3) > 0) {
        HCOMDB db;
        if (ComDBOpen(&db) == ERROR_SUCCESS) { ComDBReleasePort(db, (DWORD)_wtoi(port + 3)); ComDBClose(db); }
    }
out:
    SetupDiDestroyDeviceInfoList(set);
    return e;
}

/* Lowest pipe name not used by an existing port: ElModemSerial, ElModemSerial2, ... */
static void next_pipe(const PORT *ports, int n, wchar_t *out) {
    for (int want = 1; want <= MAX_PORTS; want++) {
        BOOL used = FALSE;
        for (int i = 0; i < n; i++) if (pipe_index(ports[i].pipe) == want) used = TRUE;
        if (!used) { if (want == 1) wcscpy(out, PIPE_BASE); else swprintf(out, 64, L"%ls%d", PIPE_BASE, want); return; }
    }
    out[0] = 0;
}

/* Driver-store packages for our hardware ID (oemNN.inf), from this or any earlier install. */
static int our_oem_infs(wchar_t names[][MAX_PATH], int max) {
    wchar_t dir[MAX_PATH], pat[MAX_PATH], path[MAX_PATH];
    GetWindowsDirectoryW(dir, MAX_PATH);
    swprintf(pat, MAX_PATH, L"%ls\\INF\\oem*.inf", dir);
    WIN32_FIND_DATAW fd; int n = 0;
    HANDLE f = FindFirstFileW(pat, &fd);
    if (f == INVALID_HANDLE_VALUE) return 0;
    do {
        swprintf(path, MAX_PATH, L"%ls\\INF\\%ls", dir, fd.cFileName);
        HINF h = SetupOpenInfFileW(path, NULL, INF_STYLE_WIN4, NULL);
        if (h == INVALID_HANDLE_VALUE) continue;
        INFCONTEXT c; BOOL ours = FALSE;
        wchar_t models[128], section[160], field[256];
        if (SetupFindFirstLineW(h, L"Manufacturer", NULL, &c) && SetupGetStringFieldW(&c, 1, models, 128, NULL)) {
            DWORD nf = SetupGetFieldCount(&c);
            for (DWORD dec = 1; dec <= nf && !ours; dec++) {
                wchar_t deco[64] = L"";
                if (dec > 1 && !SetupGetStringFieldW(&c, dec, deco, 64, NULL)) continue;
                if (dec > 1) swprintf(section, 160, L"%ls.%ls", models, deco); else wcscpy(section, models);
                INFCONTEXT m;
                if (!SetupFindFirstLineW(h, section, NULL, &m)) continue;
                do {
                    for (DWORD i = 2; i <= SetupGetFieldCount(&m); i++)
                        if (SetupGetStringFieldW(&m, i, field, 256, NULL) && !_wcsicmp(field, HWID)) ours = TRUE;
                } while (!ours && SetupFindNextLine(&m, &m));
            }
        }
        SetupCloseInfFile(h);
        if (ours && n < max) wcscpy(names[n++], fd.cFileName);
    } while (FindNextFileW(f, &fd));
    FindClose(f);
    return n;
}

/* ===================================================== commands ===================================================== */

static int cmd_install(const wchar_t *src_dir, int nports) {
    SIGNER g; PACKAGE p; RECORD old, now;
    wchar_t stage[MAX_PATH], base[MAX_PATH], cat[MAX_PATH];
    BOOL reboot = FALSE; DWORD e; int rc = 1;
    memset(&g, 0, sizeof g);
    record_read(&old);

    /* A private staging copy: only Administrators and SYSTEM can write under ProgramData\El-Modem\drvinst. */
    if (FAILED(SHGetFolderPathW(NULL, CSIDL_COMMON_APPDATA, NULL, 0, base))) return fail(L"ProgramData", ERROR_PATH_NOT_FOUND);
    swprintf(stage, MAX_PATH, L"%ls\\El-Modem", base); CreateDirectoryW(stage, NULL);
    swprintf(stage, MAX_PATH, L"%ls\\El-Modem\\drvinst", base); CreateDirectoryW(stage, NULL);
    swprintf(stage + wcslen(stage), MAX_PATH - wcslen(stage), L"\\%lu", GetCurrentProcessId());
    if (!CreateDirectoryW(stage, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) return fail(L"create staging directory", GetLastError());

    if ((e = package_open(src_dir, stage, &p))) { fail(L"read the driver package", e); goto out; }
    say(L"package %ls: catalog %ls over %d file(s)", p.inf, p.cat_name, p.nfiles);

    if ((e = signer_create(&g))) { fail(L"create the signing key and certificate", e); goto out; }
    say(L"certificate %ls  %ls", g.thumbprint, g.subject);
    if ((e = catalog_build(&p))) { fail(L"build the catalog", e); goto out; }
    swprintf(cat, MAX_PATH, L"%ls\\%ls", p.dir, p.cat_name);
    if ((e = sign_file(&g, cat))) { fail(L"sign the catalog", e); goto out; }
    say(L"catalog signed");
    if ((e = signer_delete_key(&g))) { fail(L"delete the signing key", e); goto out; }
    say(L"signing key deleted (verified): nothing else can ever be signed with this certificate");

    if ((e = store_add(L"Root", g.cert)) || (e = store_add(L"TrustedPublisher", g.cert))) { fail(L"trust the certificate", e); goto untrust; }
    if (!store_has(L"Root", g.sha1) || !store_has(L"TrustedPublisher", g.sha1)) {
        say(L"FAILED: the certificate is not in Root and TrustedPublisher after adding it"); goto untrust;
    }
    say(L"certificate trusted in LocalMachine Root and TrustedPublisher (read back)");

    wchar_t oem_path[MAX_PATH], *oem_name = NULL;
    if (!SetupCopyOEMInfW(p.inf, NULL, SPOST_PATH, 0, oem_path, MAX_PATH, NULL, &oem_name)) { fail(L"stage the driver package", GetLastError()); goto untrust; }
    say(L"staged as %ls", oem_name);
    memset(&now, 0, sizeof now);
    wcscpy(now.thumbprint, g.thumbprint);
    wcscpy(now.oem_inf, oem_name);
    if ((e = record_write(&now, g.subject))) { fail(L"write the install record", e); goto out; }

    /* Existing ports (an upgrade) move to the new package; then add ports until there are nports. */
    PORT ports[MAX_PORTS]; int n = ports_list(ports, MAX_PORTS);
    if (n) {
        BOOL rb = FALSE;
        if (!UpdateDriverForPlugAndPlayDevicesW(NULL, HWID, p.inf, INSTALLFLAG_FORCE, &rb)) { fail(L"update the existing ports", GetLastError()); goto out; }
        if (rb) reboot = TRUE;
        say(L"%d existing port(s) updated", n);
    }
    while (n < nports) {
        wchar_t pipe[64]; next_pipe(ports, n, pipe);
        if (!pipe[0]) break;
        if ((e = port_create(pipe, &reboot))) { fail(L"create a port", e); goto out; }
        say(L"port created for pipe %ls", pipe);
        n = ports_list(ports, MAX_PORTS);
    }

    /* Retire what this install replaced: every other package for our hardware ID (the previous install's, or
     * rc1's, which every port has just left), only the previous certificate, and rc1's test-signing certificate.
     * Without flags SetupUninstallOEMInf refuses a package a device still uses, so nothing live is pulled. */
    {
        wchar_t infs[16][MAX_PATH]; int ni = our_oem_infs(infs, 16);
        for (int i = 0; i < ni; i++) {
            if (!_wcsicmp(infs[i], now.oem_inf)) continue;
            if (SetupUninstallOEMInfW(infs[i], 0, NULL)) say(L"removed previous package %ls", infs[i]);
            else say(L"previous package %ls left in place (0x%08lX)", infs[i], GetLastError());
        }
    }
    BYTE old_sha1[20];
    if (old.thumbprint[0] && _wcsicmp(old.thumbprint, now.thumbprint) && unhex(old.thumbprint, old_sha1, 20)) {
        store_remove(L"Root", old_sha1); store_remove(L"TrustedPublisher", old_sha1);
        say(L"removed previous certificate %ls", old.thumbprint);
    }
    if (legacy_certs(TRUE) < 0) { say(L"FAILED: the rc1 test-signing certificate is still trusted"); goto out; }
    rc = reboot ? 3 : 0;
    goto out;

untrust:
    /* Nothing was installed with it: do not leave a trusted certificate behind. */
    store_remove(L"Root", g.sha1); store_remove(L"TrustedPublisher", g.sha1);
out:
    signer_free(&g);
    {   /* clean the staging copy; the driver store has its own copy now */
        wchar_t f[MAX_PATH];
        for (int i = 0; i < p.nfiles; i++) { swprintf(f, MAX_PATH, L"%ls\\%ls", stage, p.files[i]); DeleteFileW(f); }
        if (p.cat_name[0]) { swprintf(f, MAX_PATH, L"%ls\\%ls", stage, p.cat_name); DeleteFileW(f); }
        RemoveDirectoryW(stage);
    }
    if (rc == 3) say(L"done; Windows asks for a reboot to finish");
    else if (rc == 0) say(L"done");
    return rc;
}

static int cmd_add_port(void) {
    RECORD r; PORT ports[MAX_PORTS]; wchar_t pipe[64]; BOOL reboot = FALSE;
    if (!record_read(&r)) { say(L"the driver is not installed (run install first)"); return 1; }
    int n = ports_list(ports, MAX_PORTS);
    next_pipe(ports, n, pipe);
    if (!pipe[0]) { say(L"already %d ports", n); return 1; }
    DWORD e = port_create(pipe, &reboot);
    if (e) return fail(L"create a port", e);
    say(L"port created for pipe %ls", pipe);
    return reboot ? 3 : 0;
}

static int cmd_remove_port(const wchar_t *pipe) {
    PORT ports[MAX_PORTS]; BOOL reboot = FALSE;
    int n = ports_list(ports, MAX_PORTS), pick = -1;
    if (pipe) {
        /* exactly the named port, never another: a setup transaction undoing the port it created */
        for (int i = 0; i < n; i++) if (!_wcsicmp(ports[i].pipe, pipe)) pick = i;
        if (pick < 0) { say(L"no El-Modem port with pipe %ls", pipe); return 1; }
    } else {
        for (int i = 0; i < n; i++) if (pick < 0 || pipe_index(ports[i].pipe) > pipe_index(ports[pick].pipe)) pick = i;
    }
    if (pick < 0) { say(L"no El-Modem ports"); return 1; }
    DWORD e = port_remove(ports[pick].instance_id, &reboot);
    if (e) return fail(L"remove the port", e);
    say(L"removed %ls (%ls, pipe %ls)", ports[pick].instance_id, ports[pick].port[0] ? ports[pick].port : L"no COM name", ports[pick].pipe);
    return reboot ? 3 : 0;
}

static int cmd_remove(void) {
    RECORD r; PORT ports[MAX_PORTS]; BOOL reboot = FALSE; int rc = 0;
    record_read(&r);
    int n = ports_list(ports, MAX_PORTS);
    for (int i = 0; i < n; i++) {
        DWORD e = port_remove(ports[i].instance_id, &reboot);
        if (e) { fail(L"remove a port", e); rc = 1; } else say(L"removed %ls (%ls)", ports[i].instance_id, ports[i].port);
    }
    wchar_t infs[16][MAX_PATH]; int ni = our_oem_infs(infs, 16);
    for (int i = 0; i < ni; i++) {
        if (SetupUninstallOEMInfW(infs[i], SUOI_FORCEDELETE, NULL)) say(L"removed package %ls", infs[i]);
        else { fail(L"remove a driver package", GetLastError()); rc = 1; }
    }
    BYTE sha1[20];
    if (r.thumbprint[0] && unhex(r.thumbprint, sha1, 20)) {
        DWORD e1 = store_remove(L"Root", sha1), e2 = store_remove(L"TrustedPublisher", sha1);
        if (e1 || e2) { fail(L"remove the certificate", e1 ? e1 : e2); rc = 1; }
        else say(L"removed certificate %ls (only that one)", r.thumbprint);
    }
    if (legacy_certs(TRUE) < 0) rc = 1;
    if (!rc) RegDeleteKeyW(HKEY_LOCAL_MACHINE, REG_RECORD);
    if (rc == 0 && reboot) rc = 3;
    return rc;
}

static void json_str(const wchar_t *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == L'"' || *s == L'\\') { putchar('\\'); putchar((char)*s); }
        else if (*s < 0x20) printf("\\u%04x", *s);
        else if (*s < 0x80) putchar((char)*s);
        else printf("\\u%04x", *s);
    }
    putchar('"');
}

static int cmd_status(void) {
    RECORD r; PORT ports[MAX_PORTS]; BYTE sha1[20];
    BOOL installed = record_read(&r);
    BOOL have = r.thumbprint[0] && unhex(r.thumbprint, sha1, 20);
    int n = ports_list(ports, MAX_PORTS);
    printf("{\"installed\": %s, \"thumbprint\": ", installed ? "true" : "false"); json_str(r.thumbprint);
    printf(", \"trusted_root\": %s, \"trusted_publisher\": %s, \"oem_inf\": ",
           have && store_has(L"Root", sha1) ? "true" : "false", have && store_has(L"TrustedPublisher", sha1) ? "true" : "false");
    json_str(r.oem_inf);
    printf(", \"legacy_certs\": %d, \"ports\": [", legacy_certs(FALSE));
    for (int i = 0; i < n; i++) {
        printf("%s{\"instance_id\": ", i ? ", " : ""); json_str(ports[i].instance_id);
        printf(", \"port\": "); json_str(ports[i].port);
        printf(", \"pipe\": "); json_str(ports[i].pipe);
        printf(", \"present\": %s, \"started\": %s, \"problem\": %lu}", ports[i].present ? "true" : "false",
               ports[i].present && (ports[i].status & DN_STARTED) ? "true" : "false", ports[i].present ? ports[i].problem : 0);
    }
    printf("]}\n");
    return 0;
}

static int usage(void) {
    fwprintf(stderr, L"usage: elmodem-drvinst install [--package DIR] [--ports N]\n"
                     L"       elmodem-drvinst add-port | remove-port [--pipe NAME] | remove | status\n");
    return 2;
}

int wmain(int argc, wchar_t **argv) {
    if (argc < 2) return usage();
    const wchar_t *cmd = argv[1];
    if (!wcscmp(cmd, L"status")) return cmd_status();
    if (!is_elevated()) { say(L"%ls needs an elevated (administrator) prompt", cmd); return 1; }
    if (FAILED(CoInitializeEx(NULL, COINIT_APARTMENTTHREADED))) return 1;
    if (!wcscmp(cmd, L"install")) {
        wchar_t pkg[MAX_PATH]; int nports = 1;
        GetModuleFileNameW(NULL, pkg, MAX_PATH);
        wchar_t *slash = wcsrchr(pkg, L'\\'); if (slash) wcscpy(slash, L"\\driver");
        for (int i = 2; i < argc; i++) {
            if (!wcscmp(argv[i], L"--package") && i + 1 < argc) GetFullPathNameW(argv[++i], MAX_PATH, pkg, NULL);
            else if (!wcscmp(argv[i], L"--ports") && i + 1 < argc) nports = _wtoi(argv[++i]);
            else return usage();
        }
        if (nports < 1 || nports > MAX_PORTS) return usage();
        return cmd_install(pkg, nports);
    }
    if (!wcscmp(cmd, L"add-port")) return cmd_add_port();
    if (!wcscmp(cmd, L"remove-port")) {
        if (argc == 2) return cmd_remove_port(NULL);
        if (argc == 4 && !wcscmp(argv[2], L"--pipe") && argv[3][0]) return cmd_remove_port(argv[3]);
        return usage();
    }
    if (!wcscmp(cmd, L"remove")) return cmd_remove();
    return usage();
}
