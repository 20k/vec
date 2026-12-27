#ifndef VEC_HPP_INCLUDED
#define VEC_HPP_INCLUDED

#include <math.h>
#include <float.h>
#include <array>
#include <assert.h>
#include <concepts>
#include <vector>

#ifdef VEC_UTILITY
#include <utility>
#endif

#ifdef VEC_ALGORITHM
#include <algorithm>
#endif

//a breaking change, but aint nobody ever use this
#ifdef VEC_OSTREAM
#include <ostream>
#endif

#define M_PI		3.14159265358979323846
#define M_PIf ((float)M_PI)
#define M_SQRT1_2 0.70710678118654752440

///bad, only for temporary debugging
#define EXPAND_3(vec) vec.v[0], vec.v[1], vec.v[2]
#define EXPAND_2(vec) vec.v[0], vec.v[1]

template<typename T>
concept Vec2Ish = requires(T t)
{
    t.x + t.x;
    t.y;
};

template<typename T>
concept Vec3Ish = requires(T t)
{
    t.x + t.x;
    t.y;
    t.z;
};

template<typename T>
concept Vec4Ish = requires(T t)
{
    t.x + t.x;
    t.y;
    t.z;
    t.w;
};

template<int N, typename T>
struct vec
{
    std::array<T, N> v = {};

    static constexpr int DIM = N;

    template<typename... U>
    vec(const U&... u) : v{u...}
    {
        static_assert(sizeof...(u) == N);
    }

    vec(vec<N, T>&& other) = default;
    vec(const vec<N, T>& other) = default;

    template<typename U>
    requires (N == 2 && Vec2Ish<U>)
    vec(const U& u)
    {
        v = {u.x, u.y};
    }

    template<typename U>
    requires (N == 3 && Vec3Ish<U>)
    vec(const U& u)
    {
        v = {u.x, u.y, u.z};
    }

    template<typename U>
    requires (N == 4 && Vec4Ish<U>)
    vec(const U& u)
    {
        v = {u.x, u.y, u.z, u.w};
    }

    vec(const std::array<T, N>& other) : v(other){}
    vec(std::array<T, N>&& other) : v(std::move(other)){}

    vec() = default;
    vec<N, T>& operator=(const vec<N, T>& other) = default;
    vec<N, T>& operator=(vec<N, T>&& other) = default;

    vec<N, T>& operator=(const T& val)
    {
        static_assert(N == 1);

        for(int i=0; i<N; i++)
        {
            v[i] = val;
        }

        return *this;
    }

    T& operator[](size_t idx)
    {
        return v[idx];
    }

    const T& operator[](size_t idx) const
    {
        return v[idx];
    }

    T& x()
    {
        return v[0];
    }

    T x() const
    {
        return v[0];
    }

    T& y()
    {
        static_assert(N >= 2);

        return v[1];
    }

    T y() const
    {
        static_assert(N >= 2);

        return v[1];
    }

    T& z()
    {
        static_assert(N >= 3);

        return v[2];
    }

    T z() const
    {
        static_assert(N >= 3);

        return v[2];
    }

    T& w()
    {
        static_assert(N >= 4);

        return v[3];
    }

    T w() const
    {
        static_assert(N >= 4);

        return v[3];
    }

    template<typename U>
    U to() const
    {
        if constexpr(N == 1)
            return v[0];
        else if constexpr(N == 2)
            return {v[0], v[1]};
        else if constexpr(N == 3)
            return {v[0], v[1], v[2]};
        else if constexpr(N == 4)
            return {v[0], v[1], v[2], v[3]};
        else
            static_assert(false);
    }

    vec<2, T>& xy()
    {
        ///umm. I think I might have committed some sort of deadly sin
        ///although I believe the C spec is slightly more permitting of this than
        ///you might believe at first sight
        vec<2, T>& ret = *(vec<2, T>*)&v[0];

        return ret;
    }

    vec<2, T> xy() const
    {
        ///umm. I think I might have committed some sort of deadly sin
        ///although I believe the C spec is slightly more permitting of this than
        ///you might believe at first sight
        vec<2, T>& ret = *(vec<2, T>*)&v[0];

        return ret;
    }

    vec<2, T>& yz()
    {
        ///umm. I think I might have committed some sort of deadly sin
        ///although I believe the C spec is slightly more permitting of this than
        ///you might believe at first sight
        vec<2, T>& ret = *(vec<2, T>*)&v[1];

        return ret;
    }

    ///can't figure out an easy way to make this referency
    vec<2, T> xz() const
    {
        return {v[0], v[2]};
    }

    vec<3, T> xyz() const
    {
        return {v[0], v[1], v[2]};
    }

    vec<3, T> yzw() const requires(N >= 4)
    {
        return {v[1], v[2], v[3]};
    }

    vec<2, T> zw() const requires(N >= 4)
    {
        return {v[2], v[3]};
    }

    constexpr vec<N, T> operator+(const vec<N, T>& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] + other.v[i];
        }

        return r;
    }

    constexpr vec<N, T> operator+(const T& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] + other;
        }

        return r;
    }

    constexpr vec<N, T> operator-(const vec<N, T>& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] - other.v[i];
        }

        return r;
    }


    constexpr vec<N, T> operator-(const T& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] - other;
        }

        return r;
    }

    constexpr vec<N, T> operator*(const vec<N, T>& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] * other.v[i];
        }

        return r;
    }

    constexpr vec<N, T> operator*(const T& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] * other;
        }

        return r;
    }

    constexpr vec<N, T> operator/(const vec<N, T>& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] / other.v[i];
        }

        return r;
    }

    constexpr vec<N, T> operator/(const T& other) const
    {
        vec<N, T> r;

        for(int i=0; i<N; i++)
        {
            r.v[i] = v[i] / other;
        }

        return r;
    }

    constexpr vec<N, T>& operator+=(const vec<N, T>& other)
    {
        *this = *this + other;

        return *this;
    }

    constexpr vec<N, T>& operator-=(const vec<N, T>& other)
    {
        *this = *this - other;

        return *this;
    }

    constexpr vec<N, T>& operator*=(const vec<N, T>& other)
    {
        *this = *this * other;

        return *this;
    }

    constexpr vec<N, T>& operator/=(const vec<N, T>& other)
    {
        *this = *this / other;

        return *this;
    }

    constexpr vec<N, T>& operator+=(const T& other)
    {
        *this = *this + other;

        return *this;
    }

    constexpr vec<N, T>& operator-=(const T& other)
    {
        *this = *this - other;

        return *this;
    }

    constexpr vec<N, T>& operator*=(const T& other)
    {
        *this = *this * other;

        return *this;
    }

    constexpr vec<N, T>& operator/=(const T& other)
    {
        *this = *this / other;

        return *this;
    }

    friend
    constexpr vec<N, T> operator-(const vec<N, T>& v1)
    {
        vec<N, T> ret;

        for(int i=0; i<N; i++)
        {
            ret.v[i] = -v1.v[i];
        }

        return ret;
    }

    friend
    constexpr vec<N, T> operator*(const T& v, const vec<N, T>& v1)
    {
        vec<N, T> ret;

        for(int i=0; i<N; i++)
        {
            ret.v[i] = v * v1.v[i];
        }

        return ret;
    }

    friend
    constexpr vec<N, T> operator+(const T& v, const vec<N, T>& v1)
    {
        vec<N, T> ret;

        for(int i=0; i<N; i++)
        {
            ret.v[i] = v + v1.v[i];
        }

        return ret;
    }

    friend
    constexpr vec<N, T> operator/(const T& v, const vec<N, T>& v1)
    {
        vec<N, T> top;

        for(int i=0; i<N; i++)
            top.v[i] = v;

        return top / v1;
    }

    auto operator<=>(const vec<N, T>&) const = default;

    auto begin()
    {
        return v.begin();
    }

    auto end()
    {
        return v.end();
    }

    auto begin() const
    {
        return v.begin();
    }

    auto end() const
    {
        return v.end();
    }

    template<typename U>
    auto map(U&& func)
    {
        using type = decltype(func(T()));

        vec<N, type> ret;

        for(int i=0; i<N; i++)
        {
            ret.v[i] = func(v[i]);
        }

        return ret;
    }

    constexpr
    T squared_length() const
    {
        T sqsum = 0;

        for(int i=0; i<N; i++)
        {
            sqsum = sqsum + v[i]*v[i];
        }

        return sqsum;
    }

    constexpr
    T length() const
    {
        using namespace std;

        T l = squared_length();

        T val = sqrt(l);

        return val;
    }

    float lengthf() const
    {
        T l = squared_length();

        float val = sqrtf(l);

        return val;
    }

    constexpr
    double length_d() const
    {
        double l = 0;

        for(int i=0; i<N; i++)
        {
            l += v[i]*v[i];
        }

        return sqrt(l);
    }

    constexpr
    T sum() const
    {
        T accum = 0;

        for(int i=0; i<N; i++)
        {
            accum += v[i];
        }

        return accum;
    }

    constexpr
    T sum_absolute() const
    {
        T accum = 0;

        for(int i=0; i<N; i++)
        {
            accum += fabs(v[i]);
        }

        return accum;
    }

    constexpr
    T max_elem() const
    {
        T val = -FLT_MAX;

        for(const auto& s : v)
        {
            if(s > val)
                val = s;
        }

        return val;
    }

    constexpr
    T min_elem() const
    {
        T val = FLT_MAX;

        for(const auto& s : v)
        {
            if(s < val)
                val = s;
        }

        return val;
    }

    constexpr
    int which_element_minimum() const
    {
        float val = FLT_MAX;
        int num = -1;

        for(int i=0; i<N; i++)
        {
            if(v[i] < val)
            {
                val = v[i];
                num = i;
            }
        }

        return num;
    }

    constexpr
    float largest_elem() const
    {
        float val = -1;

        for(const auto& s : v)
        {
            float r = fabs(s);

            if(r > val)
                val = r;
        }

        return val;
    }


    vec<N, T> norm() const
    {
        T len = length();

        if constexpr(std::is_arithmetic_v<T>)
        {
            if(len < 0.00001f)
            {
                vec<N, T> ret;

                for(int i=0; i<N; i++)
                    ret.v[i] = 0.f;

                return ret;
            }
        }

        return (*this) / len;
    }

    ///only makes sense for a vec3f
    ///swap to matrices once I have any idea what is life
    ///glm or myself (;_;)
    vec<N, T> rot(const vec<3, float>& pos, const vec<3, float>& rotation) const
    {
        vec<3, float> c;
        vec<3, float> s;

        for(int i=0; i<3; i++)
        {
            c.v[i] = cos(rotation.v[i]);
            s.v[i] = sin(rotation.v[i]);
        }

        vec<3, float> rel = *this - pos;

        vec<3, float> ret;

        ret.v[0] = c.v[1] * (s.v[2] * rel.v[1] + c.v[2]*rel.v[0]) - s.v[1]*rel.v[2];
        ret.v[1] = s.v[0] * (c.v[1] * rel.v[2] + s.v[1]*(s.v[2]*rel.v[1] + c.v[2]*rel.v[0])) + c.v[0]*(c.v[2]*rel.v[1] - s.v[2]*rel.v[0]);
        ret.v[2] = c.v[0] * (c.v[1] * rel.v[2] + s.v[1]*(s.v[2]*rel.v[1] + c.v[2]*rel.v[0])) - s.v[0]*(c.v[2]*rel.v[1] - s.v[2]*rel.v[0]);

        return ret;
    }

    vec<N, T> back_rot(const vec<3, float>& position, const vec<3, float>& rotation) const
    {
        /*vec<3, float> new_pos = this->rot(position, (vec<3, float>){-rotation.v[0], 0, 0});
        new_pos = new_pos.rot(position, (vec<3, float>){0, -rotation.v[1], 0});
        new_pos = new_pos.rot(position, (vec<3, float>){0, 0, -rotation.v[2]});

        return new_pos;*/

        vec<N, T> c, s;

        for(int i=0; i<N; i++)
        {
            c.v[i] = cos(rotation.v[i]);
            s.v[i] = sin(rotation.v[i]);
        }

        vec<N, T> rel = *this - position;

        vec<N, T> ret;

        ret.x() = c.y() * c.z() * rel.x() + (s.x() * s.y() * c.z() - c.x() * s.z()) * rel.y() + (c.x() * s.y() * c.z() + s.x() * s.z()) * rel.z();
        ret.y() = (s.z() * c.y()) * rel.x() + (c.x() * c.z() + s.x() * s.y() * s.z()) * rel.y() + (-s.x() * c.z() + c.x() * s.y() * s.z()) * rel.z();
        ret.z() = -s.y() * rel.x() + (s.x() * c.y()) * rel.y() + (c.x() * c.y()) * rel.z();

        return ret;
    }

    vec<N, T> depth_project(const vec<2, float>& screen_dimensions, float field_of_view_focal_length) const
    {
        vec<3, float> pos = *this;

        pos.x() = pos.x() * field_of_view_focal_length / pos.z();
        pos.y() = pos.y() * field_of_view_focal_length / pos.z();

        pos.x() = pos.x() + screen_dimensions.x()/2;
        pos.y() = pos.y() + screen_dimensions.y()/2;

        return pos;
    }

    vec<N, T> depth_unproject(const vec<2, float>& screen_dimensions, float field_of_view_focal_length) const
    {
        vec<3, float> pos = *this;

        pos.x() = pos.x() - screen_dimensions.x()/2;
        pos.y() = pos.y() - screen_dimensions.y()/2;

        pos.x() = pos.x() * pos.z() / field_of_view_focal_length;
        pos.y() = pos.y() * pos.z() / field_of_view_focal_length;

        return pos;
    }

    ///only valid for a 2-vec
    ///need to rejiggle the templates to work this out
    vec<2, T> rot(T rot_angle) const
    {
        T len = length();

        if(len < 0.00001f)
            return *this;

        T cur_angle = angle();

        T new_angle = cur_angle + rot_angle;

        T nx = len * cos(new_angle);
        T ny = len * sin(new_angle);

        return {nx, ny};
    }

    T angle() const
    {
        return atan2(v[1], v[0]);
    }

    ///from top
    vec<3, T> get_euler() const
    {
        static_assert(N == 3, "Can only convert 3 element vectors into euler angles");

        vec<3, T> dir = *this;

        float cangle = dot(vec<3, T>{0, 1, 0}, dir.norm());

        float angle2 = acos(cangle);

        float y = atan2(dir.v[2], dir.v[0]);

        ///z y x then?
        vec<3, T> rot = {0, y, angle2};

        return rot;
    }

    #ifdef VEC_ALGORITHM
    ///min -> max
    vec<N, T> sorted()
    {
        std::vector<T> vc(v, v+N);

        std::sort(vc.begin(), vc.end());

        vec<N, T> ret;

        for(int i=0; i<N; i++)
        {
            ret.v[i] = vc[i];
        }

        return ret;
    }
    #endif

    ///so y is along rectangle axis
    ///remember, z is not along the rectangle axis, its perpendicular to x
    ///extrinsic x, y, z
    ///intrinsic z, y, x

    /*vec<3, T> get_euler_alt() const
    {
        vec<3, T> dir = *this;

        vec<3, T> pole = {0, 1, 0};

        float angle_to_pole = -atan2(dir.v[2], dir.v[1]);//acos(dot(pole, dir.norm()));

        float zc = angle_to_pole;//M_PI/2.f - angle_to_pole;

        float xc = atan2(dir.v[0], dir.v[1]) + M_PI;

        //static float test = 0.f;
        //test += 0.001f;

        vec<3, T> rot = {zc, 0.f, -xc};

        return rot;
    }*/

    explicit constexpr operator T() const
    {
        static_assert(N == 1, "Implicit T can conversion only be used on vec<1,T> types");

        return v[0];
    }

    #ifdef VEC_OSTREAM
    friend std::ostream& operator<<(std::ostream& os, const vec<N, T>& v1)
    {
        for(int i=0; i<N-1; i++)
        {
            os << std::to_string(v1.v[i]) << " ";
        }

        os << std::to_string(v1.v[N-1]);

        return os;
    }
    #endif
};

#if 1
///to future me:
///std::complex<T> is unusable, because it *requires* the type to implement operator==
namespace complex_type
{
    struct unit_i_t{};

    inline
    unit_i_t unit_i()
    {
        return unit_i_t{};
    }

    template<typename T>
    struct complex
    {
        using is_complex = std::true_type;
        using value_type = T;

        T real = T();
        T imaginary = T();

        constexpr complex(){}
        template<typename U, typename V>
        requires std::is_constructible_v<T, U> && std::is_constructible_v<T, V>
        constexpr complex(U v1, V v2) : real(std::move(v1)), imaginary(std::move(v2)) {}
        template<typename U>
        requires std::is_constructible_v<T, U>
        constexpr complex(U v1) : real(std::move(v1)), imaginary(0) {}
        constexpr complex(unit_i_t) : real(0), imaginary(1){}

        friend constexpr
        complex<T> operator+(const complex<T>& c1, const complex<T>& c2)
        {
            return complex<T>(c1.real + c2.real, c1.imaginary + c2.imaginary);
        }

        template<typename U>
        friend constexpr
        complex<T> operator+(const complex<T>& c1, const U& c2)
        {
            return c1 + complex<T>(c2, 0.f);
        }

        template<typename U>
        friend constexpr
        complex<T> operator+(const U& c1, const complex<T>& c2)
        {
            return complex<T>(c1, 0.f) + c2;
        }

        friend
        void operator+=(complex<T>& d1, const complex<T>& d2)
        {
            d1 = d1 + d2;
        }

        friend constexpr
        complex<T> operator-(const complex<T>& c1, const complex<T>& c2)
        {
            return complex<T>(c1.real - c2.real, c1.imaginary - c2.imaginary);
        }

        friend constexpr
        complex<T> operator-(const complex<T>& c1)
        {
            return complex<T>(-c1.real, -c1.imaginary);
        }

        friend constexpr
        complex<T> operator*(const complex<T>& c1, const complex<T>& c2)
        {
            return complex<T>(c1.real * c2.real - c1.imaginary * c2.imaginary, c1.imaginary * c2.real + c1.real * c2.imaginary);
        }

        template<typename U>
        friend constexpr
        complex<T> operator*(const complex<T>& c1, const U& c2)
        {
            return c1 * complex<T>(c2, 0.f);
        }

        template<typename U>
        friend constexpr
        complex<T> operator*(const U& c1, const complex<T>& c2)
        {
            return complex<T>(c1, 0.f) * c2;
        }

        friend constexpr
        complex<T> operator/(const complex<T>& c1, const complex<T>& c2)
        {
            T divisor = c2.real * c2.real + c2.imaginary * c2.imaginary;

            return complex<T>((c1.real * c2.real + c1.imaginary * c2.imaginary) / divisor, (c1.imaginary * c2.real - c1.real * c2.imaginary) / divisor);
        }
    };

    template<typename T>
    inline
    complex<T> sin(const complex<T>& c1)
    {
        return complex<T>(sin(c1.real) * cosh(c1.imaginary), cos(c1.real) * sinh(c1.imaginary));
    }

    template<typename T>
    inline
    complex<T> cos(const complex<T>& c1)
    {
        return complex<T>(cos(c1.real) * cosh(c1.imaginary), -sin(c1.real) * sinh(c1.imaginary));
    }

    template<typename T>
    constexpr
    complex<T> conjugate(const complex<T>& c1)
    {
        return complex<T>(c1.real, -c1.imaginary);
    }

    template<typename T>
    inline
    complex<T> makefinite(const complex<T>& c1)
    {
        return complex<T>(makefinite(c1.real), makefinite(c1.imaginary));
    }

    template<typename T>
    inline
    T fabs(const complex<T>& c1)
    {
        return sqrt(c1.real * c1.real + c1.imaginary * c1.imaginary);
    }

    template<typename T>
    constexpr
    T Imaginary(const complex<T>& c1)
    {
        return c1.imaginary;
    }

    template<typename T>
    constexpr
    T Real(const complex<T>& c1)
    {
        return c1.real;
    }

    template<typename T>
    constexpr
    T& Imaginary(complex<T>& c1)
    {
        return c1.imaginary;
    }

    template<typename T>
    constexpr
    T& Real(complex<T>& c1)
    {
        return c1.real;
    }

    template<typename T>
    inline
    complex<T> sqrt(const complex<T>& d1)
    {
        T r_part = sqrt(max((d1.real + sqrt(d1.real * d1.real + d1.imaginary * d1.imaginary))/2, 0));
        T i_part = sign(d1.imaginary) * sqrt(max((-d1.real + sqrt(d1.real * d1.real + d1.imaginary * d1.imaginary))/2, 0));

        return complex<T>(r_part, i_part);
    }

    template<typename T>
    constexpr
    complex<T> pow(const complex<T>& d1, int exponent)
    {
        complex<T> ret = d1;

        for(int i=0; i < exponent - 1; i++)
        {
            ret = ret * d1;
        }

        return ret;
    }

    template<typename T>
    inline
    complex<T> expi(const T& d1)
    {
        return complex<T>(cos(d1), sin(d1));
    }
}

template<typename T>
inline
complex_type::complex<T> csqrt(const T& d1)
{
    T is_negative = signbit(d1);

    T positive_sqrt = sqrt(fabs(d1));

    return complex_type::complex<T>(select(positive_sqrt, T{0}, is_negative), select(T{0}, positive_sqrt, is_negative));
}
#endif

template<int N, typename T>
inline
vec<2, T> s_xz(const vec<N, T>& v)
{
    static_assert(N >= 3, "Not enough elements for xz swizzle");

    return {v.v[0], v.v[2]};
}

template<int N, typename T>
inline
vec<2, T> s_xy(const vec<N, T>& v)
{
    static_assert(N >= 2, "Not enough elements for xy swizzle");

    return {v.v[0], v.v[1]};
}

template<int N, typename T>
inline
vec<2, T> s_yz(const vec<N, T>& v)
{
    static_assert(N >= 3, "Not enough elements for xy swizzle");

    return {v.v[1], v.v[2]};
}

template<int N, typename T>
inline
vec<2, T> s_zy(const vec<N, T>& v)
{
    static_assert(N >= 3, "Not enough elements for xy swizzle");

    return {v.v[2], v.v[1]};
}

template<int N, typename T>
inline
vec<3, T> s_xz_to_xyz(const vec<2, T>& v)
{
    return {v.v[0], 0.f, v.v[1]};
}

template<int N, typename T>
inline
vec<N, T> sqrtf(const vec<N, T>& v)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = sqrtf(v.v[i]);
    }

    return ret;
}

template<typename T, typename U>
bool approx_equal(T v1, U v2, float bound = 0.0001f)
{
    return v1 >= v2 - bound && v1 < v2 + bound;
}

///r theta, phi
template<typename T>
inline
vec<3, T> cartesian_to_polar(const vec<3, T>& cartesian)
{
    float r = cartesian.length();
    float theta = acos(cartesian.v[2] / r);
    float phi = atan2(cartesian.v[1], cartesian.v[0]);

    return {r, theta, phi};
}

template<typename T>
inline
vec<3, T> polar_to_cartesian(const vec<3, T>& polar)
{
    float r = polar.v[0];
    float theta = polar.v[1];
    float phi = polar.v[2];

    float x = r * sin(theta) * cos(phi);
    float y = r * sin(theta) * sin(phi);
    float z = r * cos(theta);

    return {x, y, z};
}

template<typename T>
inline
vec<2, T> radius_angle_to_vec(T radius, T angle)
{
    vec<2, T> ret;

    ret.v[0] = cos(angle) * radius;
    ret.v[1] = sin(angle) * radius;

    return ret;
}

template<int N, typename T>
inline
vec<N, T> round(const vec<N, T>& v)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = roundf(v.v[i]);
    }

    return ret;
}

template<int N, typename T>
inline
vec<N, T> trunc(const vec<N, T>& v)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = truncf(v.v[i]);
    }

    return ret;
}

/*template<int N, typename T>
inline
vec<N, T> round_to_multiple(const vec<N, T>& v, float multiple)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = v.v[i] / multiple;
        ret.v[i] = round(ret.v[i]);
        ret.v[i] *= multiple;
    }

    return ret;
}*/

template<typename T>
T round_to_multiple(const T& v, float multiple)
{
    T ret;

    ret = v / multiple;

    ret = round(ret);

    return ret * multiple;
}

template<int N, typename T>
inline
vec<N, T> vcos(const vec<N, T>& v)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = cos(v.v[i]);
    }

    return ret;
}

template<int N, typename T>
inline
vec<N, T> vsin(const vec<N, T>& v)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = sin(v.v[i]);
    }

    return ret;
}

/*template<int N, typename T>
bool operator<(const vec<N, T>& v1, const vec<N, T>& v2)
{
    for(int i=0; i<N; i++)
    {
        if(v1.v[i] < v2.v[i])
            return true;
        if(v1.v[i] > v2.v[i])
            return false;
    }

    return false;
}*/

#define V3to4(x) {x.v[0], x.v[1], x.v[2], x.v[3]}

typedef vec<4, float> vec4f;
typedef vec<3, float> vec3f;
typedef vec<2, float> vec2f;
typedef vec<1, float> vec1f;

typedef vec<4, double> vec4d;
typedef vec<3, double> vec3d;
typedef vec<2, double> vec2d;
typedef vec<1, double> vec1d;

typedef vec<4, int> vec4i;
typedef vec<3, int> vec3i;
typedef vec<2, int> vec2i;
typedef vec<1, int> vec1i;

namespace cl_adl
{
    ///compatibility with the OpenCL library
    template<typename T, int N>
    inline
    std::array<T, N> type_to_array(const vec<N, T>& in)
    {
        std::array<T, N> ret;

        for(int i=0; i < N; i++)
        {
            ret[i] = in.v[i];
        }

        return ret;
    }
}

template<int N, typename T>
inline
vec<N, T> val_to_vec(float val)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = val;
    }

    return ret;
}

#ifdef VEC_RAND
inline float randf_s()
{
    return (float)rand() / (RAND_MAX + 1.f);
}

///both of these functions are stolen shamelessly off stackoverflow
///https://stackoverflow.com/questions/686353/c-random-float-number-generation
inline float randf_s(float M, float N)
{
    return M + (rand() / ( (RAND_MAX + 1.f) / (N-M) ) ) ;
}
#endif

///https://stackoverflow.com/questions/2328258/cumulative-normal-distribution-function-in-c-c
inline float normal_cdf(float value)
{
   return 0.5f * erfc(-value * M_SQRT1_2);
}

template<int N, typename T>
bool any_nan(const vec<N, T>& v)
{
    using namespace std;

    for(int i=0; i<N; i++)
    {
        if(isnan(v.v[i]))
            return true;
    }

    return false;
}

#ifdef VEC_UTILITY
inline
std::pair<vec2f, vec2f> points_to_rect(vec2f start, vec2f fin)
{
    vec2f tl = {std::min(start.x(), fin.x()), std::min(start.y(), fin.y())};
    vec2f br = {std::max(start.x(), fin.x()), std::max(start.y(), fin.y())};

    return {tl, br};
}
#endif

inline
bool rect_intersect(vec2f a1, vec2f a2, vec2f b1, vec2f b2)
{
    return a1.x() < b2.x() && a2.x() > b1.x() &&
           a1.y() < b2.y() && a2.y() > b1.y();
}

#ifdef VEC_RAND
template<int N, typename T>
inline
vec<N, T> randf(float M, float MN)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = randf_s(M, MN);
    }

    return ret;
}

template<int N, typename T>
inline
vec<N, T> randv(const vec<N, T>& vm, const vec<N, T>& vmn)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = randf_s(vm.v[i], vmn.v[i]);
    }

    return ret;
}

template<int N, typename T>
inline
vec<N, T> randf()
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = randf_s();
    }

    return ret;
}
#endif

///falls into the pidgeonhole trap
///and also std::minstd_rand isn't a very good rng, so will be replaced with a T at a later date
///unfortunately the distributions in <random> are unspecified, so will not get the same results
///across platforms, making them useless for anything which needs reproducible random numbers, aka everything
template<typename T>
inline
float rand_det_s(T& rnd, float M, float MN)
{
    float scaled = (rnd() - rnd.min()) / (float)(rnd.max() - rnd.min() + 1.f);

    return scaled * (MN - M) + M;
}

template<int N, typename T, typename U>
inline
vec<N, T> rand_det(U& rnd, const vec<N, T>& M, const vec<N, T>& MN)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = rand_det_s(rnd, M.v[i], MN.v[i]);
    }

    return ret;
}

template<typename T>
inline
int random_select_with_val(const T& random, const std::vector<T>& weights)
{
    if(weights.size() == 0)
        throw std::runtime_error("Needs 1+ probabilities");

    std::vector<T> accum;
    accum.reserve(weights.size());

    T total_probability = 0;

    for(auto i : weights)
    {
        if(i < 0)
            i = 0;

        total_probability += i;
        accum.push_back(total_probability);
    }

    ///so say we have an in vector [0.2, 0.5, 0.1, 0.7]
    ///we build a vector [0.2, 0.7, 0.8, 1.5]
    ///and a total probability of 1.5

    if(total_probability > T{0.000001f})
    {
        for(auto& i : accum)
        {
            i = i / total_probability;
        }
    }
    else
    {
        return -1;
    }

    ///selects the last element in the case we don't have enough probability
    ///not really a good solution
    ///accum.back() is always guaranteed to be 1 though
    accum.back() = 1;

    ///normalise array, eg divide everything by 1.5

    for(int i=0; i < (int)weights.size(); i++)
    {
        T left_probability = (i == 0) ? 0 : accum[i-1];
        T my_probability = accum[i];

        if(random >= left_probability && random <= my_probability)
            return i;
    }

    throw std::runtime_error("No probability found, implementation error");
}

template<typename T, typename rng>
inline
int random_select_with_weights(rng& my_rng, const std::vector<T>& weights)
{
    return random_select_with_val(rand_det_s(my_rng, 0.f, 1.f), weights);
}

template<int N, typename T, typename U, typename V>
inline
vec<N, T> clamp(vec<N, T> v1, U p1, V p2)
{
    for(int i=0; i<N; i++)
    {
        v1.v[i] = v1.v[i] < p1 ? p1 : v1.v[i];
        v1.v[i] = v1.v[i] > p2 ? p2 : v1.v[i];
    }

    return v1;
}

template<typename T, typename U>
concept BoolComparable = requires(T x, U y)
{
    {x < y} -> std::same_as<bool>;
};

template<typename T, typename U, typename V>
requires BoolComparable<T, U> && BoolComparable<T, V>
inline
T clamp(T v1, U p1, V p2)
{
    v1 = v1 < p1 ? p1 : v1;
    v1 = v1 > p2 ? p2 : v1;

    return v1;
}

template<int N, typename T, typename U, typename V>
inline
vec<N, T> clamp(const vec<N, T>& v1, const vec<N, U>& p1, const vec<N, V>& p2)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = v1.v[i] < p1.v[i] ? p1.v[i] : v1.v[i];
        ret.v[i] = ret.v[i] > p2.v[i] ? p2.v[i] : ret.v[i];
    }

    return ret;
}

template<int N, typename T, typename U>
vec<N, T> pow(const vec<N, T>& v1, U p)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = pow(v1.v[i], p);
    }

    return ret;
}

template<int N, typename T, typename U>
vec<N, T> pow(const vec<N, T>& v1, const vec<N, U>& p)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = pow(v1.v[i], p.v[i]);
    }

    return ret;
}

///nicked off stackoverflow
template <typename T> int signum(T val) {
    return (T(0) < val) - (val < T(0));
}

template<int N, typename T>
vec<N, T> signum(const vec<N, T>& in)
{
    vec<N, T> ret;

    for(int i=0; i < N; i++)
    {
        ret.v[i] = signum(in.v[i]);
    }

    return ret;
}


///0 -> 1, returns packed RGBA uint
inline
unsigned int rgba_to_uint(const vec<4, float>& rgba)
{
    static_assert(sizeof(unsigned int) == 4);

    vec<4, float> val = clamp(rgba, 0.f, 1.f);

    unsigned char r = val.v[0] * 255;
    unsigned char g = val.v[1] * 255;
    unsigned char b = val.v[2] * 255;
    unsigned char a = val.v[3] * 255;

    unsigned int ret = (r << 24) | (g << 16) | (b << 8) | a;

    return ret;
}

inline
unsigned int rgba_to_uint(const vec<3, float>& rgb)
{
    return rgba_to_uint(vec4f{rgb.v[0], rgb.v[1], rgb.v[2], 1.f});
}

template<typename T>
inline
T srgb_to_lin(const T& in)
{
    if(in < 0.04045)
        return in / 12.92;
    else
        return pow((in + 0.055) / 1.055, 2.4);
}

///https://chilliant.blogspot.com/2012/08/srgb-approximations-for-hlsl.html
template<int N, typename T>
inline
vec<N, T> srgb_to_lin(const vec<N, T>& in)
{
    auto ret = in;

    for(int i=0; i < N; i++)
    {
        ret[i] = srgb_to_lin(in[i]);
    }

    return ret;
}

///thanks to https://chilliant.blogspot.com/2012/08/srgb-approximations-for-hlsl.html for the approximations
template<int N, typename T>
inline
constexpr vec<N, T> srgb_to_lin_approx(const vec<N, T>& in)
{
    return
    0.012522878f * in +
    0.682171111f * in * in +
    0.305306011f * in * in * in;
}

template<typename T>
inline
T lin_to_srgb(const T& in)
{
    if(in <= 0.0031308)
        return in * 12.92;
    else
        return 1.055 * pow(in, 1.0 / 2.4) - 0.055;
}

template<int N, typename T>
inline
vec<N, T> lin_to_srgb(const vec<N, T>& in)
{
    auto ret = in;

    for(int i=0; i < N; i++)
    {
        ret[i] = lin_to_srgb(in[i]);
    }

    return ret;
}

template<int N, typename T>
inline
constexpr vec<N, T> lin_to_srgb_approx(const vec<N, T>& in)
{
    vec<N, T> S1 = sqrtf(in);
    vec<N, T> S2 = sqrtf(S1);
    vec<N, T> S3 = sqrtf(S2);

    return 0.662002687f * S1 + 0.684122060f * S2 - 0.323583601f * S3 - 0.0225411470f * in;
}

template<typename T>
inline
constexpr vec<3, T> linear_rgb_to_XYZ(const vec<3, T>& in)
{
    float X = 0.4124564f * in.x() + 0.3575761f * in.y() + 0.1804375f * in.z();
    float Y = 0.2126729f * in.x() + 0.7151522f * in.y() + 0.0721750f * in.z();
    float Z = 0.0193339f * in.x() + 0.1191920f * in.y() + 0.9503041f * in.z();

    return {X, Y, Z};
}

template<typename T>
inline
constexpr vec<3, T> XYZ_to_linear_rgb(const vec<3, T>& in)
{
    float r = 3.2404542f * in.x() + -1.5371385f * in.y() + -0.4985314f * in.z();
    float g = -0.9692660f * in.x() + 1.8760108f * in.y() + 0.0415560f * in.z();
    float b = 0.0556434f * in.x() + -0.2040259f * in.y() + 1.0572252f * in.z();

    return {r, g, b};
}

inline vec3f rot(const vec3f& p1, const vec3f& pos, const vec3f& rot)
{
    return p1.rot(pos, rot);
}

inline vec3f back_rot(const vec3f& p1, const vec3f& pos, const vec3f& rot)
{
    return p1.back_rot(pos, rot);
}

template<int N, typename T>
inline vec<N, T> cross(const vec<N, T>& v1, const vec<N, T>& v2)
{
    static_assert(N == 3, "Error cross product only defined for N == 3");

    vec<N, T> ret;

    ret.v[0] = v1.v[1] * v2.v[2] - v1.v[2] * v2.v[1];
    ret.v[1] = v1.v[2] * v2.v[0] - v1.v[0] * v2.v[2];
    ret.v[2] = v1.v[0] * v2.v[1] - v1.v[1] * v2.v[0];

    return ret;
}

///counterclockwise
template<int N, typename T>
inline vec<N, T> perpendicular(const vec<N, T>& v1)
{
    return {-v1.v[1], v1.v[0]};
}

template<int N, typename T>
inline T dot(const vec<N, T>& v1, const vec<N, T>& v2)
{
    T ret = 0;

    for(int i=0; i<N; i++)
    {
        ret += v1.v[i] * v2.v[i];
    }

    return ret;
}

template<int N, typename T>
inline
T angle_between_vectors(const vec<N, T>& v1, const vec<N, T>& v2)
{
    return acos(clamp(dot(v1.norm(), v2.norm()), -1.f, 1.f));
}

template<int N, typename T>
inline
T signed_angle_between_vectors(const vec<N, T>& v1, const vec<N, T>& v2)
{
    vec<N, T> perp = perpendicular(v1.norm());

    float angle = angle_between_vectors(v1, v2);

    if(dot(perp, v2) < 0)
    {
        angle = -angle;
    }

    ///v1 + angle = v2
    return angle;
}

///cos_angle must be [0, 1]
template<int N, typename T>
inline
bool angle_lies_between_vectors_cos(const vec<N, T>& v1, const vec<N, T>& v2_normalised, float cos_angle)
{
    ///dot(a, b) = |a| |b| cos t

    ///trying to eliminate the normalisation of a, in this case b is always normalised
    ///dot(a, b) ^ 2 = (|a| * |b| * cos t) ^ 2
    ///dot(a, b) ^ 2 = |a|^2 * |b|^2 * (cos t)^2
    ///dot(a, b) ^ 2 = |a|^2 * |b|^2 * (cos t)^2
    ///so in my case, |b|^2 = 1
    ///dot(a, b) ^ 2 = |a|^2 * (cos t)^2
    ///(dot(a, b) ^ 2) / (|a|^2) = (cos t) ^ 2

    /*float top = dot(v1, v2_normalised);
    float bot = v1.squared_length();

    float sign_top = signum(top);
    float sign_bot = signum(cos_angle);

    return sign_top * (top * top / bot) >= sign_bot * cos_angle * cos_angle;*/

    if(cos_angle == -1)
        return true;

    return dot(v1, v2_normalised) >= cos_angle;
}

/*inline vec3f operator-(float v, const vec3f& v1)
{
    return v1 - v;
}*/

///should convert these functions to be N/T

constexpr float r2d(float v)
{
    return (v / (M_PI*2.f)) * 360.f;
}

template<int N, typename T>
inline vec<N, T> fabs(const vec<N, T>& v)
{
    vec<N, T> v1;

    for(int i=0; i<N; i++)
    {
        v1.v[i] = fabs(v.v[i]);
    }

    return v1;
}

template<int N, typename T, typename U>
inline vec<N, T> fmod(const vec<N, T>& v, U n)
{
    vec<N, T> v1;

    for(int i=0; i<N; i++)
    {
        v1.v[i] = fmod(v.v[i], n);
    }

    return v1;
}

template<typename T, typename U>
inline T modulus_positive(T t, U n)
{
    ///floor not trunc like fmod
    return t - floor(t/n) * n;
}

template<int N, typename T, typename U>
inline vec<N, T> modulus_positive(const vec<N, T>& v, U n)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = modulus_positive(v.v[i], n);
    }

    return ret;
}

template<int N, typename T>
inline vec<N, T> frac(const vec<N, T>& v)
{
    vec<N, T> v1 = fmod(v, (T)1.);

    return v1;
}

template<int N, typename T>
inline vec<N, T> floor(const vec<N, T>& v)
{
    vec<N, T> v1;

    for(int i=0; i<N; i++)
    {
        v1.v[i] = floorf(v.v[i]);
    }

    return v1;
}

template<int N, typename T>
inline vec<N, T> ceil(const vec<N, T>& v)
{
    vec<N, T> v1;

    for(int i=0; i<N; i++)
    {
        v1.v[i] = ceilf(v.v[i]);
    }

    return v1;
}

template<int N, typename T>
inline vec<N, T> ceil_away_from_zero(const vec<N, T>& v1)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        if(v1.v[i] >= 0)
            ret.v[i] = ceil(v1.v[i]);
        if(v1.v[i] < 0)
            ret.v[i] = floor(v1.v[i]);
    }

    return ret;
}

template<int N, typename T>
inline vec<N, T> min(const vec<N, T>& v1, const vec<N, T>& v2)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = std::min(v1.v[i], v2.v[i]);
    }

    return ret;
}

template<int N, typename T>
inline vec<N, T> max(const vec<N, T>& v1, const vec<N, T>& v2)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = std::max(v1.v[i], v2.v[i]);
    }

    return ret;
}

template<int N, typename T, typename U>
inline vec<N, T> min(const vec<N, T>& v1, U v2)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = std::min(v1.v[i], (T)v2);
    }

    return ret;
}

template<int N, typename T, typename U>
inline vec<N, T> max(const vec<N, T>& v1, U v2)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = std::max(v1.v[i], (T)v2);
    }

    return ret;
}

template<int N, typename T>
inline vec<N, T> axis_angle(const vec<N, T>& v, const vec<N, T>& axis, float angle)
{
    return cos(angle) * v + sin(angle) * cross(axis, v) + (1.f - cos(angle)) * dot(axis, v) * axis;
}

inline
vec3f aa_to_euler(const vec3f& axis, float angle)
{
    vec3f naxis = axis.norm();

    float s = sin(angle);
	float c = cos(angle);
	float t = 1-c;

	float x = naxis.v[0];
	float y = naxis.v[0];
	float z = naxis.v[0];

	if ((x*y*t + z*s) > 0.998f)
    { // north pole singularity detected
		float heading = 2*atan2(x*sin(angle/2), cos(angle/2));
		float attitude = M_PI/2;
		float bank = 0;

		return {attitude, heading, bank};
	}

	if ((x*y*t + z*s) < -0.998)
    { // south pole singularity detected
		float heading = -2*atan2(x*sin(angle/2), cos(angle/2));
		float attitude = -M_PI/2;
		float bank = 0;

        return {attitude, heading, bank};
	}

	float heading = atan2(y * s- x * z * t , 1 - (y*y+ z*z ) * t);
	float attitude = asin(x * y * t + z * s) ;
	float bank = atan2(x * s - y * z * t , 1 - (x*x + z*z) * t);

	return {attitude, heading, bank};
}

template<typename U>
inline vec<4, float> rgba_to_vec(const U& rgba)
{
    vec<4, float> ret;

    ret.v[0] = rgba.r;
    ret.v[1] = rgba.g;
    ret.v[2] = rgba.b;
    ret.v[3] = rgba.a;

    return ret;
}

///could probably sfinae this
template<typename U>
inline vec<4, float> xyzw_to_vec(const U& xyzw)
{
    vec<4, float> ret;

    ret.v[0] = xyzw.x;
    ret.v[1] = xyzw.y;
    ret.v[2] = xyzw.z;
    ret.v[3] = xyzw.w;

    return ret;
}

///could probably sfinae this
template<typename U>
inline vec<4, float> xyzwf_to_vec(const U& xyzw)
{
    vec<4, float> ret;

    ret.v[0] = xyzw.x();
    ret.v[1] = xyzw.y();
    ret.v[2] = xyzw.z();
    ret.v[3] = xyzw.w();

    return ret;
}

///could probably sfinae this
template<typename U>
inline vec<3, float> xyz_to_vec(const U& xyz)
{
    vec<3, float> ret;

    ret.v[0] = xyz.x;
    ret.v[1] = xyz.y;
    ret.v[2] = xyz.z;

    return ret;
}

/*template<typename U, typename T = decltype(U::x())>
inline vec<3, float> xyz_to_vec(const U& xyz)
{
    vec<3, float> ret;

    ret.v[0] = xyz.x();
    ret.v[1] = xyz.y();
    ret.v[2] = xyz.z();

    return ret;
}*/

template<typename U>
inline vec<3, float> xyzf_to_vec(const U& xyz)
{
    vec<3, float> ret;

    ret.v[0] = xyz.x();
    ret.v[1] = xyz.y();
    ret.v[2] = xyz.z();

    return ret;
}

template<typename U>
inline vec<2, float> xy_to_vec(const U& xyz)
{
    vec<2, float> ret;

    ret.v[0] = xyz.x;
    ret.v[1] = xyz.y;

    return ret;
}

template<typename U>
inline vec<3, float> bt_xyz_to_vec(const U& xyz)
{
    vec<3, float> ret;

    ret.v[0] = xyz.getX();
    ret.v[1] = xyz.getY();
    ret.v[2] = xyz.getZ();

    return ret;
}

template<typename U, typename T, int N>
inline vec<N, T> conv(const vec<N, U>& v1)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = v1.v[i];
    }

    return ret;
}

///there's probably a better way of doing this
template<typename U, typename T>
inline U conv_implicit(const vec<2, T>& v1)
{
    return {v1.v[0], v1.v[1]};
}

template<typename U, typename T>
inline U conv_implicit(const vec<3, T>& v1)
{
    return {v1.v[0], v1.v[1], v1.v[2]};
}

template<typename U, typename T>
inline U conv_implicit(const vec<4, T>& v1)
{
    return {v1.v[0], v1.v[1], v1.v[2], v1.v[3]};
}

template<typename U, typename T>
inline U conv_implicit(const T& q)
{
    return {q.q.v[0], q.q.v[1], q.q.v[2], q.q.v[3]};
}

template<int N, typename T>
constexpr vec<N, T> d2r(const vec<N, T>& v1)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = (v1.v[i] / 360.f) * M_PI * 2;
    }

    return ret;
}

constexpr float d2r(const float& v1)
{
    float ret = (v1 / 360.f) * M_PI * 2;

    return ret;
}

inline float mix(float p1, float p2, float a)
{
    return p1 * (1.f - a) + p2 * a;
}

inline double mix(double p1, double p2, double a)
{
    return p1 * (1.f - a) + p2 * a;
}

inline float cos_mix(float p1, float p2, float a)
{
    float mu2 = (1.f - cos(a * M_PI))/2.f;

    return mix(p1, p2, mu2);
}

template<int N, typename T>
inline vec<N, T> mix(const vec<N, T>& v1, const vec<N, T>& v2, float a)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = v1.v[i] * (1.f - a) + v2.v[i] * a;//v1.v[i] + (v2.v[i] - v1.v[i]) * a;
    }

    return ret;
}

template<int N, typename T>
inline vec<N, T> mix(const vec<N, T>& v1, const vec<N, T>& v2, const vec<N, T>& a)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = v1.v[i] * (1.f - a.v[i]) + v2.v[i] * a.v[i];
    }

    return ret;
}

template<int N, typename T>
inline vec<N, T> mix3(const vec<N, T>& v1, const vec<N, T>& mid, const vec<N, T>& v2, float a)
{
    if(a <= 0.5f)
    {
        return mix(v1, mid, a * 2.f);
    }
    else
    {
        return mix(mid, v2, (a - 0.5f) * 2.f);
    }
}

inline float mix3(float v1, float mid, float v2, float a)
{
    if(a <= 0.5f)
    {
        return mix(v1, mid, a * 2.f);
    }
    else
    {
        return mix(mid, v2, (a - 0.5f) * 2.f);
    }
}

template<int N, typename T>
inline vec<N, T> cos_mix(const vec<N, T>& v1, const vec<N, T>& v2, float a)
{
    vec<N, T> ret;

    for(int i=0; i<N; i++)
    {
        ret.v[i] = cos_mix(v1.v[i], v2.v[i], a);
    }

    return ret;
}

/*template<int N, typename T>
inline vec<N, T> slerp(const vec<N, T>& v1, const vec<N, T>& v2, float a)
{
    vec<N, T> ret;

    ///im sure you can convert the cos of a number to the sign, rather than doing this
    float angle = acos(dot(v1.norm(), v2.norm()));

    if(angle < 0.0001f && angle >= -0.0001f)
        return mix(v1, v2, a);

    float a1 = sin((1 - a) * angle) / sin(angle);
    float a2 = sin(a * angle) / sin(angle);

    ret = a1 * v1 + a2 * v2;

    return ret;
}*/

template<typename T>
void piecewise_linear(T& accumulator, T mstart, T mend, float mstart_frac, float mend_frac, float val)
{
    if(val == mstart_frac)
    {
        accumulator = mstart;
        return;
    }

    if(val == mend_frac)
    {
        accumulator = mend;
        return;
    }

    if(val <= mstart_frac || val > mend_frac)
        return;

    float modified = (val - mstart_frac) / (mend_frac - mstart_frac);

    accumulator = mix(mstart, mend, modified);
}

template<int N, typename T>
inline vec<N, T> slerp(const vec<N, T>& v1, const vec<N, T>& v2, float a)
{
    vec<N, T> ret;

    if(v1.length() * v2.length() < 0.001f)
        return v1;

    float acos_arg = dot(v1, v2) / (v1.length() * v2.length());

    ///im sure you can convert the cos of a number to the sign, rather than doing this
    float angle = acos(clamp(acos_arg, -1, 1));

    if(sin(angle) < 0.01f && sin(angle) >= -0.01f)
        return mix(v1, v2, a);

    float a1 = sin((1 - a) * angle) / sin(angle);
    float a2 = sin(a * angle) / sin(angle);

    ret = a1 * v1 + a2 * v2;

    return ret;
}

template<int N, typename T>
inline vec<N, T> slerp3(const vec<N, T>& v1, const vec<N, T>& mid, const vec<N, T>& v2, float a)
{
    if(a <= 0.5f)
    {
        return slerp(v1, mid, a * 2.f);
    }
    else
    {
        return slerp(mid, v2, (a - 0.5f) * 2.f);
    }
}

template<int N, typename T>
inline
vec<N, T> cosint(const vec<N, T>& v1, const vec<N, T>& v2, float a)
{
    float mu2 = (1.f-cosf(a*M_PI))/2.f;

    return v1*(1-mu2) + v2*mu2;
}

template<int N, typename T>
inline
vec<N, T> cosint3(const vec<N, T>& v1, const vec<N, T>& mid, const vec<N, T>& v2, float a)
{
    if(a <= 0.5f)
    {
        return cosint(v1, mid, a * 2.f);
    }
    else
    {
        return cosint(mid, v2, (a - 0.5f) * 2.f);
    }
}

/*template<int N, typename T>
inline
vec<N, T> rejection(const vec<N, T>& v1, const vec<N, T>& v2)
{
    vec<N, T> me_to_them = v2 - v1;

    me_to_them = me_to_them.norm();

    float scalar_proj = dot(move_dir, me_to_them);

    vec<N, T> to_them_relative = scalar_proj * me_to_them;

    vec<N, T> perp = move_dir - to_them_relative;

    return perp;
}*/

/*float cosif3(float y1, float y2, float y3, float frac)
{
    float fsin = sin(frac * M_PI);

    float val;

    if(frac < 0.5f)
    {
        val = (1.f - fsin) * y1 + fsin * y2;
    }
    else
    {
        val = (fsin) * y2 + (1.f - fsin) * y3;
    }

    return val;
}*/

template<int N, typename T>
inline
vec<N, T> ray_plane_intersect(const vec<N, T>& ray_dir, const vec<N, T>& ray_pos, const vec<N, T>& plane_normal, const vec<N, T>& plane_pos)
{
    float d = dot((plane_pos - ray_pos), plane_normal) / dot(ray_dir, plane_normal);

    return d * ray_dir + ray_pos;
}

template<int N, typename T>
inline
vec<N, T> projection(const vec<N, T>& v1, const vec<N, T>& dir)
{
    vec<N, T> ndir = dir.norm();

    float a1 = dot(v1, ndir);

    return a1 * ndir;
}

template<int N, typename T>
[[deprecated]]
inline
vec<N, T> reflect(const vec<N, T>& v1, const vec<N, T>& normal)
{
    return (v1.norm() - 2.f * dot(v1.norm(), normal.norm()) * normal.norm()) * v1.norm() * v1.length();
}

template<int N, typename T>
inline
vec<N, T> reflect2(const vec<N, T>& v1, const vec<N, T>& normal)
{
    vec3f n = normal.norm();

    return v1 - T{2.f} * dot(n, v1) * n;
}

template<int N, typename T>
inline vec<N, T> generate_flat_normal(const vec<N, T>& p1, const vec<N, T>& p2, const vec<N, T>& p3)
{
    return cross((p2 - p1).norm(), (p3 - p1).norm()).norm();
}

#ifdef VEC_ALGORITHM
///t should be some container of vec3f
///sorted via 0 -> about vector, plane perpendicular to that
///I should probably make the second version an overload/specialisation, rather than a runtime check
///performance isnt 100% important though currently
template<typename T>
inline std::vector<vec3f> sort_anticlockwise(const T& in, const vec3f& about, std::vector<std::pair<float, int>>* pass_out = nullptr)
{
    int num = in.size();

    std::vector<vec3f> out;
    std::vector<std::pair<float, int>> intermediate;

    out.reserve(num);
    intermediate.reserve(num);

    vec3f euler = about.get_euler();

    vec3f centre_point = about.back_rot((vec3f){0,0,0}, euler);

    vec2f centre_2d = vec2f{centre_point.v[0], centre_point.v[2]};

    for(int i=0; i<num; i++)
    {
        vec3f vec_pos = in[i];

        vec3f rotated = vec_pos.back_rot((vec3f){0,0,0}, euler);

        vec2f rot_2d = vec2f{rotated.v[0], rotated.v[2]};

        vec2f rel = rot_2d - centre_2d;

        float angle = rel.angle();

        intermediate.push_back({angle, i});
    }

    std::sort(intermediate.begin(), intermediate.end(),
              [](auto i1, auto i2)
              {
                  return i1.first < i2.first;
              }
              );

    for(auto& i : intermediate)
    {
        out.push_back(in[i.second]);
    }

    if(pass_out != nullptr)
    {
        *pass_out = std::move(intermediate);
    }

    return out;
}
#endif

template<int N, typename T, typename U>
inline
void line_draw_helper(const vec<N, T>& start, const vec<N, T>& finish, vec<N, T>& out_dir, U& num)
{
    vec<N, T> dir = (finish - start);
    T dist = dir.largest_elem();

    dir = dir / dist;

    out_dir = dir;
    num = dist;
}

///there is almost certainly a better way to do this
///this function doesn't work properly, don't use it
inline
float circle_minimum_distance(float v1, float v2)
{
    v1 = fmodf(v1, M_PI * 2.f);
    v2 = fmodf(v2, M_PI * 2.f);

    float d1 = fabs(v2 - v1);
    float d2 = fabs(v2 - v1 - M_PI*2.f);
    float d3 = fabs(v2 - v1 + M_PI*2.f);

    vec3f v = vec3f{d1, d2, d3};

    if(v.which_element_minimum() == 0)
    {
        return v2 - v1;
    }

    if(v.which_element_minimum() == 1)
    {
        return v2 - v1 - M_PI*2.f;
    }

    if(v.which_element_minimum() == 2)
    {
        return v2 - v1 + M_PI*2.f;
    }

    return 0.f;
    //float result = std::min(d1, std::min(d2, d3));
}

///rename this function
///returns vector from point to line
template<int N, typename T>
inline
vec<N, T> point2line_shortest(const vec<N, T>& lp, const vec<N, T>& ldir, const vec<N, T>& p)
{
    vec<N, T> ret;

    auto n = ldir.norm();

    ret = (lp - p) - dot(lp - p, n) * n;

    return ret;
}

template<typename T>
inline
vec<2, T> point2line_intersection(const vec<2, T>& p1, const vec<2, T>& p2, const vec<2, T>& p3, const vec<2, T>& p4)
{
    float x1 = p1.x();
    float x2 = p2.x();
    float x3 = p3.x();
    float x4 = p4.x();

    float y1 = p1.y();
    float y2 = p2.y();
    float y3 = p3.y();
    float y4 = p4.y();

    float div = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);

    float xp = (x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4);
    float yp = (x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4);

    if(fabs(div) <= 0.001)
    {
        xp = 0;
        yp = 0;
    }
    else
    {
        xp /= div;
        yp /= div;
    }

    return {xp, yp};
}

template<typename T>
inline
vec<2, T> point2line_intersection2(const vec<2, T>& p1, const vec<2, T>& p2, const vec<2, T>& p3, const vec<2, T>& p4, bool& has_result)
{
    float x1 = p1.x();
    float x2 = p2.x();
    float x3 = p3.x();
    float x4 = p4.x();

    float y1 = p1.y();
    float y2 = p2.y();
    float y3 = p3.y();
    float y4 = p4.y();

    float div = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);

    float xp = (x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4);
    float yp = (x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4);

    if(fabs(div) <= 0.001)
    {
        has_result = false;
        xp = 0;
        yp = 0;
    }
    else
    {
        has_result = true;
        xp /= div;
        yp /= div;
    }

    return {xp, yp};
}

template<typename T>
inline
float point2circle_shortest_distance(const vec<2, T>& centre, float radius, const vec<2, T>& point)
{
    return fabs((point - centre).length() - radius);
}

///https://stackoverflow.com/questions/401847/circle-rectangle-collision-detection-intersection
inline
bool rect_circle_intersect(vec2f rect_pos, vec2f rect_half_dim, vec2f circle_pos, float circle_rad)
{
    vec2f rtl = rect_pos - rect_half_dim;
    vec2f rbr = rect_pos + rect_half_dim;

    vec2f clpos = clamp(circle_pos, rtl, rbr);
    vec2f dist = circle_pos - clpos;

    float dist_sq = dist.squared_length();

    return dist_sq < circle_rad * circle_rad;

    /*vec2f circle_distance = fabs(circle_pos - rect_pos);


    if (circle_distance.x() > (rect_half_dim.x() + circle_rad)) { return false; }
    if (circle_distance.y() > (rect_half_dim.y() + circle_rad)) { return false; }

    if (circle_distance.x() <= (rect_half_dim.x())) { return true; }
    if (circle_distance.y() <= (rect_half_dim.y())) { return true; }

    float corner_distance_sq = (circle_distance - rect_half_dim).squared_length();

    return corner_distance_sq <= circle_rad*circle_rad;*/
}

inline
bool rect_intersects_doughnut(vec2f rect_pos, vec2f rect_half_dim, vec2f circle_pos, float rad_1, float rad_2)
{
    ///so if it intersects with the larger circle, the only failure case is that all the points lie solely within
    ///the smaller circle

    vec2f tl = rect_pos - rect_half_dim;
    vec2f tr = rect_pos + vec2f{rect_half_dim.x(), -rect_half_dim.y()};
    vec2f bl = rect_pos + vec2f{-rect_half_dim.x(), rect_half_dim.y()};
    vec2f br = rect_pos + rect_half_dim;

    vec2f rtl = tl - circle_pos;
    vec2f rtr = tr - circle_pos;
    vec2f rbl = bl - circle_pos;
    vec2f rbr = br - circle_pos;

    float rad_sq = rad_1 * rad_1;

    if(rtl.squared_length() < rad_sq &&
       rtr.squared_length() < rad_sq &&
       rbl.squared_length() < rad_sq &&
       rbr.squared_length() < rad_sq)
        return false;

    return rect_circle_intersect(rect_pos, rect_half_dim, circle_pos, rad_2);
}

///https://stackoverflow.com/questions/1560492/how-to-tell-whether-a-point-is-to-the-right-or-left-side-of-a-line
template<typename T>
inline
bool is_left_side(const vec<2, T>& l1, const vec<2, float>& l2, const vec<2, float>& lp)
{
    return ((l2.v[0] - l1.v[0]) * (lp.v[1] - l1.v[1]) - (l2.v[1] - l1.v[1]) * (lp.v[0] - l1.v[0])) > 0;
}

template<int N, typename T>
inline
vec<N, T> clamp_angle(const vec<N, T>& in_vector, const vec<N, T>& direction, float max_angle)
{
    vec<N, T> evector = in_vector;

    if(fabs(angle_between_vectors(direction, evector)) > max_angle)
    {
        T angle_signed = signed_angle_between_vectors(direction, evector);

        evector = direction.rot(signum(angle_signed) * max_angle) * evector.length();
    }

    return evector;
}

template<int N, typename T>
struct mat
{
    T v[N][N] = {{0}};

    mat()
    {
        for(int j=0; j<N; j++)
        {
            for(int i=0; i<N; i++)
            {
                v[j][i] = 0;
            }
        }
    }

    mat<N, T> from_vec(vec3f v1, vec3f v2, vec3f v3) const
    {
        mat<N, T> m;

        for(int i=0; i<3; i++)
            m.v[0][i] = v1.v[i];

        for(int i=0; i<3; i++)
            m.v[1][i] = v2.v[i];

        for(int i=0; i<3; i++)
            m.v[2][i] = v3.v[i];

        return m;
    }

    void load(vec3f v1, vec3f v2, vec3f v3)
    {
        for(int i=0; i<3; i++)
            v[0][i] = v1.v[i];

        for(int i=0; i<3; i++)
            v[1][i] = v2.v[i];

        for(int i=0; i<3; i++)
            v[2][i] = v3.v[i];
    }

    float det() const
    {
        static_assert(N == 3, "N must be 3");

        float a11, a12, a13, a21, a22, a23, a31, a32, a33;

        a11 = v[0][0];
        a12 = v[0][1];
        a13 = v[0][2];

        a21 = v[1][0];
        a22 = v[1][1];
        a23 = v[1][2];

        a31 = v[2][0];
        a32 = v[2][1];
        a33 = v[2][2];

        ///get determinant
        float d = a11*a22*a33 + a21*a32*a13 + a31*a12*a23 - a11*a32*a23 - a31*a22*a13 - a21*a12*a33;

        return d;
    }

    mat<3, T> invert() const
    {
        float d = T{1}/det();

        float a11, a12, a13, a21, a22, a23, a31, a32, a33;

        a11 = v[0][0];
        a12 = v[0][1];
        a13 = v[0][2];

        a21 = v[1][0];
        a22 = v[1][1];
        a23 = v[1][2];

        a31 = v[2][0];
        a32 = v[2][1];
        a33 = v[2][2];


        vec3f ir1, ir2, ir3;

        ir1.v[0] = a22 * a33 - a23 * a32;
        ir1.v[1] = a13 * a32 - a12 * a33;
        ir1.v[2] = a12 * a23 - a13 * a22;

        ir2.v[0] = a23 * a31 - a21 * a33;
        ir2.v[1] = a11 * a33 - a13 * a31;
        ir2.v[2] = a13 * a21 - a11 * a23;

        ir3.v[0] = a21 * a32 - a22 * a31;
        ir3.v[1] = a12 * a31 - a11 * a32;
        ir3.v[2] = a11 * a22 - a12 * a21;

        ir1 = ir1 * d;
        ir2 = ir2 * d;
        ir3 = ir3 * d;

        return from_vec(ir1, ir2, ir3);
    }

    vec<3, T> get_v1() const
    {
        return {v[0][0], v[0][1], v[0][2]};
    }
    vec<3, T> get_v2() const
    {
        return {v[1][0], v[1][1], v[1][2]};
    }
    vec<3, T> get_v3() const
    {
        return {v[2][0], v[2][1], v[2][2]};
    }

    mat<N, T> identity()
    {
        mat<N, T> ret;

        for(int i=0; i<N; i++)
        {
            ret.v[i][i] = 1;
        }

        return ret;
    }

    ///ffs this was wrong
    mat<3, float> skew_symmetric_cross_product(vec3f cr)
    {
        mat<3, float> ret;

        ret.load({0, -cr.v[2], cr.v[1]},
                 {cr.v[2], 0, -cr.v[0]},
                 {-cr.v[1], cr.v[0], 0});

        return ret;
    }

    #if 0
    void from_dir(vec3f dir)
    {
        /*vec3f up = {0, 1, 0};

        vec3f xaxis = cross(up, dir).norm();
        vec3f yaxis = cross(dir, xaxis).norm();

        v[0][0] = xaxis.v[0];
        v[0][1] = yaxis.v[0];
        v[0][2] = dir.v[0];

        v[1][0] = xaxis.v[1];
        v[1][1] = yaxis.v[1];
        v[1][2] = dir.v[1];

        v[2][0] = xaxis.v[2];
        v[2][1] = yaxis.v[2];
        v[2][2] = dir.v[2];*/


    }
    #endif

    mat<3, float> XRot(float angle)
    {
        float c = cos(angle);
        float s = sin(angle);

        mat<3, float> v1;

        v1.load({1, 0, 0}, {0, c, s}, {0, -s, c});

        return v1;
    }

    mat<3, float> YRot(float angle)
    {
        float c = cos(angle);
        float s = sin(angle);

        mat<3, float> v2;

        v2.load({c, 0, -s}, {0, 1, 0}, {s, 0, c});

        return v2;
    }

    mat<3, float> ZRot(float angle)
    {
        float c = cos(angle);
        float s = sin(angle);

        mat<3, float> v3;

        v3.load({c, s, 0}, {-s, c, 0}, {0, 0, 1});

        return v3;
    }

    void load_rotation_matrix(vec3f _rotation)
    {
        /*vec3f c;
        vec3f s;

        for(int i=0; i<3; i++)
        {
            c.v[i] = cos(rotation.v[i]);
            s.v[i] = sin(rotation.v[i]);
        }

        ///rotation matrix
        //vec3f r1 = {c.v[1]*c.v[2], -c.v[1]*s.v[2], s.v[1]};
        //vec3f r2 = {c.v[0]*s.v[2] + c.v[2]*s.v[0]*s.v[1], c.v[0]*c.v[2] - s.v[0]*s.v[1]*s.v[2], -c.v[1]*s.v[0]};
        //vec3f r3 = {s.v[0]*s.v[2] - c.v[0]*c.v[2]*s.v[1], c.v[2]*s.v[0] + c.v[0]*s.v[1]*s.v[2], c.v[1]*c.v[0]};

        vec3f r1 = {c.v[1] * c.v[2], c.v[0] * s.v[2] + s.v[0] * s.v[1] * c.v[2], s.v[0] * s.v[2] - c.v[0] * s.v[1] * c.v[2]};
        vec3f r2 = {-c.v[1] * s.v[2], c.v[0] * c.v[2] - s.v[0] * s.v[1] * s.v[2], s.v[0] * c.v[2] + c.v[0] * s.v[1] * s.v[2]};
        vec3f r3 = {s.v[1], -s.v[0] * c.v[1], c.v[0] * c.v[1]};

        load(r1, r2, r3);*/

        vec3f rotation = {_rotation.v[0], _rotation.v[1], _rotation.v[2]};

        //rotation = rotation + M_PI/2.f;

        vec3f c = vcos(rotation);
        vec3f s = vsin(rotation);

        //printf("%f %f\n", c.v[1], s.v[1]);

        mat<3, float> v1;

        v1.load({1, 0, 0}, {0, c.v[0], s.v[0]}, {0, -s.v[0], c.v[0]});

        mat<3, float> v2;

        v2.load({c.v[1], 0, -s.v[1]}, {0, 1, 0}, {s.v[1], 0, c.v[1]});

        mat<3, float> v3;

        v3.load({c.v[2], s.v[2], 0}, {-s.v[2], c.v[2], 0}, {0, 0, 1});


        *this = v1 * v2 * v3;
    }

    ///fix the nan
    ///nanananananananana batman
    ///i'm pretty sure this doesn't work
    vec3f get_rotation()
    {
        vec3f rotation;

        ///need to deal with v[2][2] very close to 0

        float s2 = -v[0][2];

        ///so... s2 might be broken if we're here?
        //bool ruh_roh = s2 < -0.995 || s2 >= 0.995;

        float possible_t1_1 = asin(s2);
        //float possible_t1_2 = M_PI - asin(s2);

        //float cp1 = cos(possible_t1_1);
        //float cp2 = cos(possible_t1_2);

        ///should really handle the 0/0 / 0/0 case
        float possible_v0_1 = atan2(v[1][2], v[2][2]);
        //float possible_v0_2 = atan2(v[1][2] / cp2, v[2][2] / cp2);

        float possible_v2_1 = atan2(v[0][1], v[0][0]);
        //float possible_v2_2 = atan2(v[0][1] / cp2, v[0][0] / cp2);

        ///they both represent the same rotation, we just need to convert when we cross the midpoint
        //vec3f rotated_point = (vec3f){0, 0, 1}.rot({0,0,0}, {possible_v0_1, possible_t1_1, possible_v2_1});

        //vec3f normal = {0, 0, 1};

        //float cangle = dot(normal, rotated_point);

        ///nope
        ///but the problem is just which one of these two we pick
        ///so we're getting close
        ///we just need to define which hemisphere we're on
        ///which can't be THAT hard

        ///ok, so this doesnt work for z rotation
        //if(fabs(acos(cangle)) < M_PI/2)
        {
            return {possible_v0_1, possible_t1_1, possible_v2_1};
        }

        //return {possible_v0_2, possible_t1_2, possible_v2_2};

        ///c2 approximately 0
        ///v[0] wrong

        //float c2 = cos(asin(s2));

        //float natural_sign = 1;

        //if(c2 < 0)
        //    natural_sign = -1;

        //printf("natsign %f %f\n", natural_sign, s2);

        //rotation.v[0] = atan2(v[1][2], v[2][2]);
        //rotation.v[1] = asin(s2);
        //rotation.v[2] = atan2(v[0][1], v[0][0]);

        //printf("r1 %f %f %f\n", rotation.v[0], rotation.v[1], rotation.v[2]);


        ///alternate calculation for v[0]
        ///SIGH, have to handle all the fucking polarity cases
        ///piece of shit eat more wanker euler
        /*if(ruh_roh)
        {
            //rotation.v[0] = atan2(-v[2][1], v[1][1]);

            ///in the case of this, rotation.v[2] is ALSO broken
            ///FOR FUCKS SAKE
            ///WHAT IS THIS




            float s3 = sin(rotation.v[2]);
            float c3 = cos(rotation.v[2]);

            if(s2 > 0.995)
            {
                float c3m1 = (v[1][1] + v[2][0]) / 2;

                float a3m1 = acos(c3m1);

                rotation.v[0] = rotation.v[2] - a3m1;
            }
            else
            {
                float s3p1 = -(v[1][0] + v[2][1]) / 2;

                float a3p1 = asin(s3p1);

                rotation.v[0] = a3p1 - rotation.v[2];
            }
        }*/

        //printf("%f %f\n", v[0][0], v[0][2]);

        //printf("r0 %f s2 %f\n", rotation.v[0], s2);

        //printf("err %f %f %i\n", s2, v[2][2], ruh_roh);

        //printf("[2][2] %f\n", v[2][2]);

        return rotation;
    }

    vec<N, T> operator*(const vec<N, T>& other) const
    {
        vec<N, T> val;

        /*val.v[0] = v[0][0] * other.v[0] + v[0][1] * other.v[1] + v[0][2] * other.v[2];
        val.v[1] = v[1][0] * other.v[0] + v[1][1] * other.v[1] + v[1][2] * other.v[2];
        val.v[2] = v[2][0] * other.v[0] + v[2][1] * other.v[1] + v[2][2] * other.v[2];*/

        for(int i=0; i<N; i++)
        {
            float accum = 0;

            for(int j=0; j<N; j++)
            {
                accum += v[i][j] * other.v[j];
            }

            val.v[i] = accum;
        }

        return val;
    }

    mat<N, T> operator*(const mat<N, T>& other) const
    {
        mat<N, T> ret;

        for(int j=0; j<N; j++)
        {
            for(int i=0; i<N; i++)
            {
                //float val = v[j][0] * other.v[0][i] + v[j][1] * other.v[1][i] + v[j][2] * other.v[2][i];

                float accum = 0;

                for(int k=0; k<N; k++)
                {
                    accum += v[j][k] * other.v[k][i];
                }

                ret.v[j][i] = accum;
            }
        }

        return ret;
    }

    mat<3, T> operator*(const T& other) const
    {
        mat<3, T> ret;

        for(int j=0; j<3; j++)
        {
            for(int i=0; i<3; i++)
            {
                ret.v[j][i] = v[j][i] * other;
            }
        }

        return ret;
    }

    mat<N, T> operator+(const mat<N, T>& other) const
    {
        mat<N, T> ret;

        for(int j=0; j<N; j++)
        {
            for(int i=0; i<N; i++)
            {
                ret.v[j][i] = v[j][i] + other.v[j][i];
            }
        }

        return ret;
    }

    mat<N, T> transp()
    {
        mat<N, T> ret;

        for(int j=0; j<N; j++)
        {
            for(int i=0; i<N; i++)
            {
                ret.v[j][i] = v[i][j];
            }
        }

        return ret;
    }

    #ifdef VEC_OSTREAM
    friend std::ostream& operator<<(std::ostream& os, const mat<N, T>& v1)
    {
        for(int j=0; j<N; j++)
        {
            for(int i=0; i<N; i++)
                os << std::to_string(v1.v[j][i]) << " ";

            os << std::endl;
        }

        return os;
    }
    #endif
};

typedef mat<3, float> mat3f;

inline
mat3f tensor_product(vec3f v1, vec3f v2)
{
    mat3f ret;

    for(int j=0; j<3; j++)
    {
        for(int i=0; i<3; i++)
        {
            ret.v[j][i] = v1.v[j] * v2.v[i];
        }
    }

    return ret;
}

///need to fix for a == b = I, and a == -b = -I
///although the latter does not seem valid
inline
vec3f mat_from_dir(vec3f d1, vec3f d2)
{
    d1 = d1.norm();
    d2 = d2.norm();

    vec3f d = cross(d1, d2).norm();
    float c = dot(d1, d2);

    float s = sin(acos(c));

    ///so, d, acos(c) would be axis angle

    mat<3, float> skew_symmetric;
    skew_symmetric = skew_symmetric.skew_symmetric_cross_product(d);

    mat<3, float> unit;

    unit = unit.identity();

    mat<3, float> ret = unit * c + skew_symmetric * s + tensor_product(d, d) * (1.f - c);

    //std::cout << d << std::endl;

    return ret.get_rotation();
}

inline
mat3f map_unit_a_to_b(vec3f a, vec3f b)
{
    mat3f I;
    I = I.identity();

    a = a.norm();
    b = b.norm();

    vec3f v = cross(a, b);

    mat3f skew;

    skew = skew.skew_symmetric_cross_product(v);

    float s = v.length();
    float c = dot(a,b);

    //printf("sc %f %f\n", s, c);

    //std::cout << skew << "\n skew\n";

    if(c > 0.99995)
    {
        mat3f none;
        none.load_rotation_matrix({0,0,0});

        return none;
    }

    mat3f ret = I + skew + skew*skew * ((1 - c) / (s*s));

    return ret;
}

///http://www.euclideanspace.com/maths/geometry/rotations/conversions/angleToMatrix/
inline
mat3f axis_angle_to_mat(vec3f axis, float angle)
{
    float c = cos(angle);
    float s = sin(angle);
    float t = 1.f - c;

    axis = axis.norm();

    float x = axis.v[0];
    float y = axis.v[1];
    float z = axis.v[2];

    mat3f m;

    m.v[0][0] = t*x*x + c;
    m.v[0][1] = t*x*y - z*s;
    m.v[0][2] = t*x*z + y*s;

    m.v[1][0] = t*x*y + z*s;
    m.v[1][1] = t*y*y + c;
    m.v[1][2] = t*y*z - x*s;

    m.v[2][0] = t*x*z - y*s;
    m.v[2][1] = t*y*z + x*s;
    m.v[2][2] = t*z*z + c;

    return m;
}

template<typename T>
struct quaternion_base
{
    vec<4, T> q = {0,0,0,1};

    quaternion_base(){}

    quaternion_base(const T& v1, const T& v2, const T& v3, const T& v4)
    {
        q = {v1, v2, v3, v4};
    }

    quaternion_base(std::initializer_list<T> in)
    {
        assert(in.size() == 4);

        int idx = 0;

        for(const auto& i : in)
        {
            q[idx++] = i;
        }
    }

    void load_from_matrix(const mat<3, T>& m)
    {
        vec4f l;

        T m00 = m.v[0][0];
        T m11 = m.v[1][1];
        T m22 = m.v[2][2];

        l.v[3] = sqrt( std::max( 0.f, 1 + m00 + m11 + m22 ) ) / 2;
        l.v[0] = sqrt( std::max( 0.f, 1 + m00 - m11 - m22 ) ) / 2;
        l.v[1] = sqrt( std::max( 0.f, 1 - m00 + m11 - m22 ) ) / 2;
        l.v[2] = sqrt( std::max( 0.f, 1 - m00 - m11 + m22 ) ) / 2;

        T m21 = m.v[2][1];
        T m12 = m.v[1][2];
        T m02 = m.v[0][2];
        T m20 = m.v[2][0];
        T m10 = m.v[1][0];
        T m01 = m.v[0][1];

        //int s1 = signum(m21 - m12);
        //int s2 = signum(m02 - m20);
        //int s3 = signum(m10 - m01);

        using namespace std;

        l.v[0] = copysign( l.v[0], m21 - m12 );
        l.v[1] = copysign( l.v[1], m02 - m20 );
        l.v[2] = copysign( l.v[2], m10 - m01 );

        q = l;
    }

    ///this * ret == q
    quaternion_base<T> get_difference(quaternion_base<T> q) const
    {
        return inverse() * q;
    }

    void load_from_euler(vec<3, T> _rot)
    {
        mat<3, T> mat;
        mat.load_rotation_matrix(_rot);

        load_from_matrix(mat);
    }

    void from_vec(const vec<4, T>& raw)
    {
        q = raw;
    }

    quaternion_base<T> operator*(const quaternion_base<T>& other) const
    {
        quaternion_base<T> ret;

        ret.q.v[0] = q.v[3] * other.q.v[0] + q.v[0] * other.q.v[3] + q.v[1] * other.q.v[2] - q.v[2] * other.q.v[1];
        ret.q.v[1] = q.v[3] * other.q.v[1] + q.v[1] * other.q.v[3] + q.v[2] * other.q.v[0] - q.v[0] * other.q.v[2];
        ret.q.v[2] = q.v[3] * other.q.v[2] + q.v[2] * other.q.v[3] + q.v[0] * other.q.v[1] - q.v[1] * other.q.v[0];
        ret.q.v[3] = q.v[3] * other.q.v[3] - q.v[0] * other.q.v[0] - q.v[1] * other.q.v[1] - q.v[2] * other.q.v[2];

        return ret.norm();
    }

    ///http://number-none.com/product/Understanding%20Slerp,%20Then%20Not%20Using%20It/
    ///we could use nlerp, but then the page provides a slerp implementation
    ///soo.. uuuh.. Sorry page author
    ///although they use numerically instable interpolation for the numerically unstable case,
    ///so now i feel like i can gloat at least
    ///http://www.mrpt.org/tutorials/programming/maths-and-geometry/slerp-interpolation/
    ///seems more legit
    ///q1.q * (1.f - t) + q2.q * t, perhaps backwards to what you'd expect
    static
    quaternion_base<T> slerp(const quaternion_base<T>& q1, const quaternion_base<T>& q2, float t)
    {
        float d = dot(q1.q, q2.q);

        const float threshold = 0.9995f;

        if(d > threshold)
        {
            quaternion_base<T> nq;

            nq.q = q1.q * (1.f - t) + q2.q * t;

            ///can... can this even not be normalised?
            ///i'm starting to trust this code less
            return nq.norm();
        }

        d = clamp(d, -1.f, 1.f);

        bool is_negative = false;

        if(d < 0)
        {
            is_negative = true;
            d = -d;
        }

        float theta = acos(d);
        float sintheta = sin(theta);

        float A = sin((1.f - t) * theta) / sintheta;
        float B = sin(t * theta) / sintheta;

        if(is_negative)
        {
            quaternion_base<T> ret;
            ret.from_vec({A * q1.q - B * q2.q});

            return ret.norm();
        }

        quaternion_base<T> ret;
        ret.from_vec({A * q1.q + B * q2.q});

        return ret.norm();
    }

    ///http://www.euclideanspace.com/maths/geometry/rotations/conversions/quaternionToMatrix/
    mat<3, T> get_rotation_matrix() const
    {
        mat<3, T> m;

        T qx = q.v[0];
        T qy = q.v[1];
        T qz = q.v[2];
        T qw = q.v[3];

        m.v[0][0] = 1 - 2*qy*qy - 2*qz*qz;
        m.v[0][1] = 2*qx*qy - 2*qz*qw;
        m.v[0][2] = 2*qx*qz + 2*qy*qw;

        m.v[1][0] = 2*qx*qy + 2*qz*qw;
        m.v[1][1] = 1 - 2*qx*qx - 2*qz*qz;
        m.v[1][2] = 2*qy*qz - 2*qx*qw;

        m.v[2][0] = 2*qx*qz - 2*qy*qw;
        m.v[2][1] = 2*qy*qz + 2*qx*qw;
        m.v[2][2] = 1 - 2*qx*qx - 2*qy*qy;

        return m;
    }

    quaternion_base<T> norm() const
    {
        /*float w = q.v[3];

        quaternion ret;

        ret.q.v[0] = q.v[0] / w;
        ret.q.v[1] = q.v[1] / w;
        ret.q.v[2] = q.v[2] / w;
        ret.q.v[3] = 1;

        return ret;*/

        quaternion_base<T> ret;

        ret.q = q.norm();

        return ret;
    }

    quaternion_base<T> conjugate() const
    {
        quaternion_base<T> ret;

        ret.q = q;

        ret.q.v[0] = -ret.q.v[0];
        ret.q.v[1] = -ret.q.v[1];
        ret.q.v[2] = -ret.q.v[2];

        return ret;
    }

    quaternion_base<T> inverse() const
    {
        quaternion_base<T> conj = conjugate();

        auto l = conj.q / q.squared_length();

        quaternion_base<T> q;
        q.q = l;

        return q;
    }

    vec<4, T> to_axis_angle() const
    {
        T qx = q.v[0];
        T qy = q.v[1];
        T qz = q.v[2];
        T qw = q.v[3];

        T angle = 2 * acos(qw);
        T x = qx / sqrt(1-qw*qw);
        T y = qy / sqrt(1-qw*qw);
        T z = qz / sqrt(1-qw*qw);

        if(qw >= 0.99999f)
        {
            x = 1;
            y = 0;
            z = 0;
            angle = 0;
        }

        vec3f dir = {x, y, z};
        dir = dir.norm();

        return {dir.x(), dir.y(), dir.z(), angle};
    }

    void load_from_axis_angle(const vec<4, T>& aa)
    {
        vec<3, T> axis = aa.xyz().norm();
        T angle = aa.w();

        q.v[0] = axis.x() * sin(angle/2);
        q.v[1] = axis.y() * sin(angle/2);
        q.v[2] = axis.z() * sin(angle/2);
        q.v[3] = cos(angle/2);

        q = q.norm();
    }

    void load_from_axis_angle(const vec<3, T>& axis, const T& angle)
    {
        return load_from_axis_angle({axis[0], axis[1], axis[2], angle});
    }

    T x()
    {
       return q.x();
    }

    T y()
    {
       return q.y();
    }

    T z()
    {
       return q.z();
    }

    T w()
    {
       return q.w();
    }

    quaternion_base<T> identity() const
    {
        return {{0, 0, 0, 1}};
    }

    #ifdef VEC_OSTREAM
    friend std::ostream& operator<<(std::ostream& os, const quaternion_base<T>& v1)
    {
        for(int i=0; i<4-1; i++)
        {
            os << std::to_string(v1.q.v[i]) << " ";
        }

        os << std::to_string(v1.q.v[4-1]);

        return os;
    }
    #endif

    T get_scalar() const
    {
        return q.w();
    }

    vec<3, T> get_vector() const
    {
        return {q.x(), q.y(), q.z()};
    }

    T& operator[](size_t idx)
    {
        return q[idx];
    }

    const T& operator[](size_t idx) const
    {
        return q[idx];
    }
};

template<typename T>
inline
T angle_between_quaternions(const quaternion_base<T>& q1, const quaternion_base<T>& q2)
{
    auto Z = q1.conjugate() * q2;

    return 2 * atan2(Z.get_vector().length(), Z.get_scalar());
}

template<typename T>
inline
quaternion_base<T> slerp(const quaternion_base<T>& q1, const quaternion_base<T>& q2, const T& a)
{
    return quaternion_base<T>::slerp(q1, q2, a);
}

using quaternion = quaternion_base<float>;

template<typename T>
inline
vec<3, T> rot_quat(vec<3, T> point, quaternion_base<T> q)
{
    q = q.norm();

    vec<3, T> t = 2.f * cross(q.q.xyz(), point);

    return point + q.q.w() * t + cross(q.q.xyz(), t);
}

template<typename T>
inline
vec<3, T> back_rot_quat(vec<3, T> point, quaternion_base<T> q)
{
    return rot_quat(point, q.conjugate());
}

inline
quaternion look_at_quat(vec3f forw, vec3f up)
{
    forw = forw.norm();
    up = up.norm();

    float cangle = dot(forw, up);

    float angle = acos(cangle);

    vec3f axis = cross(up, forw).norm();

    quaternion q;
    q.load_from_axis_angle({axis.v[0], axis.v[1], axis.v[2], angle});

    return q;
}

inline
quaternion convert_leap_quaternion(quaternion q)
{
    vec4f aa = q.to_axis_angle();

    aa.v[0] = -aa.v[0];
    aa.v[1] = -aa.v[1];

    q.load_from_axis_angle(aa);

    return q;
}

template<typename T>
inline
quaternion convert_from_leap_quaternion(T ql)
{
    quaternion q = {{ql.x, ql.y, ql.z, ql.w}};

    return convert_leap_quaternion(q);
}

template<typename T>
inline
quaternion convert_from_bullet_quaternion(T ql)
{
    quaternion q = {{ql.x(), ql.y(), ql.z(), ql.w()}};

    return q;
}

///something i found in their source, ???
inline
mat3f leapquat_to_mat(quaternion q)
{
    float d = q.q.length() * q.q.length();

    float s = 2.f / d;

    vec4f v = q.q;

    float xs = v.v[0] * s, ys = v.v[1] * s, zs = v.v[2] * s;
    float wx = v.v[3] * xs, wy = v.v[3] * ys, wz = v.v[3] * zs;
    float xx = v.v[0] * xs, xy = v.v[0] * ys, xz = v.v[0] * zs;
    float yy = v.v[1] * ys, yz = v.v[1] * zs, zz = v.v[2] * zs;

    vec3f r1 = {1.f - (yy + zz), xy + wz, xz - wy};
    vec3f r2 = {xy - wz, 1.f - (xx + zz), yz + wx};
    vec3f r3 = {xz + wy, yz - wx, 1.f - (xx + yy)};

    mat3f m;

    m.load(r1, r2, r3);

    return m;
}

#ifndef NO_QUAT_ALIAS
typedef quaternion quat;
#endif

#endif // VEC_HPP_INCLUDED
