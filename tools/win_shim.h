#define _GNU_SOURCE
/* Linux shim so the reference C engine (main branch engine/nvme_engine_u.c) builds for tools/parity_vs_c.py: GPU worker / CUDA paths stay disabled.
   gcc -O3 -march=native -ffp-contract=off -fopenmp -include tools/win_shim.h nvme_engine_u.c -o nvme_engine_u -lm */
#include <sched.h>
#include <sys/ioctl.h>
#include <unistd.h>
typedef unsigned long DWORD; typedef void *HANDLE; typedef void *HMODULE; typedef int BOOL;
#define TRUE 1
#define FALSE 0
#define MAX_PATH 600
#define INFINITE 0xFFFFFFFFul
#define WAIT_OBJECT_0 0
#define STD_INPUT_HANDLE ((DWORD)-10)
#define STD_ERROR_HANDLE ((DWORD)-12)
#define STARTF_USESTDHANDLES 0x100
#define HANDLE_FLAG_INHERIT 1
#define THREAD_PRIORITY_HIGHEST 2
#define THREAD_PRIORITY_ABOVE_NORMAL 1
typedef struct { DWORD nLength; void *lpSecurityDescriptor; BOOL bInheritHandle; } SECURITY_ATTRIBUTES;
typedef struct { DWORD cb; DWORD dwFlags; HANDLE hStdInput, hStdOutput, hStdError; } STARTUPINFOA;
typedef struct { HANDLE hProcess, hThread; } PROCESS_INFORMATION;
static inline HANDLE CreateEventA(void *a, BOOL m, BOOL i, const char *n) { (void)a; (void)m; (void)i; (void)n; return (HANDLE)1; }
static inline BOOL SetEvent(HANDLE h) { (void)h; return 1; }
static inline DWORD WaitForSingleObject(HANDLE h, DWORD ms) { (void)h; usleep(ms == INFINITE ? 1000 : ms * 1000); return 0; }
static inline BOOL CloseHandle(HANDLE h) { (void)h; return 1; }
static inline HANDLE GetCurrentThread(void) { return 0; }
static inline BOOL SetThreadPriority(HANDLE h, int p) { (void)h; (void)p; return 1; }
static inline void SwitchToThread(void) { sched_yield(); }
static inline HANDLE GetStdHandle(DWORD k) { return (HANDLE)(long)k; }
static inline BOOL PeekNamedPipe(HANDLE h, void *b, DWORD n, DWORD *r, DWORD *avail, DWORD *l) { (void)h; (void)b; (void)n; (void)r; (void)l; int a = 0; if (ioctl(0, FIONREAD, &a)) return 0; *avail = (DWORD)a; return 1; }
static inline HMODULE LoadLibraryA(const char *p) { (void)p; return NULL; }
static inline void *GetProcAddress(HMODULE h, const char *n) { (void)h; (void)n; return NULL; }
static inline DWORD GetModuleFileNameA(HMODULE h, char *p, DWORD n) { (void)h; snprintf(p, n, "./x"); return 3; }
static inline BOOL CreatePipe(HANDLE *a, HANDLE *b, SECURITY_ATTRIBUTES *s, DWORD n) { (void)a; (void)b; (void)s; (void)n; return 0; }
static inline BOOL SetHandleInformation(HANDLE h, DWORD a, DWORD b) { (void)h; (void)a; (void)b; return 1; }
static inline BOOL CreateProcessA(const char *a, char *b, void *c, void *d, BOOL e, DWORD f, void *g, const char *h, STARTUPINFOA *i, PROCESS_INFORMATION *j) { (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i; (void)j; return 0; }
static inline BOOL ReadFile(HANDLE h, void *b, DWORD n, DWORD *r, void *o) { (void)h; (void)b; (void)n; (void)o; *r = 0; return 0; }
static inline BOOL WriteFile(HANDLE h, const void *b, DWORD n, DWORD *w, void *o) { (void)h; (void)b; (void)n; (void)o; *w = 0; return 0; }
static inline BOOL TerminateProcess(HANDLE h, int c) { (void)h; (void)c; return 1; }
