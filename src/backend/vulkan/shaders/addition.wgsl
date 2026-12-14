// Exact binary32 addition, including subnormals on flush-to-zero devices.
// Align the smaller magnitude with three guard, round and sticky bits.
fn add_margin(a:u32,b:u32)->u32 {
    let swap=(a & 0x7fffffffu)<(b & 0x7fffffffu);
    let x=select(a,b,swap);
    let y=select(b,a,swap);
    let sign=x & 0x80000000u;
    let ex=(x>>23u)&255u;
    let ey=(y>>23u)&255u;
    if ex==255u {return x;}
    if (x&0x7fffffffu)==0u {return x&y;}
    var e=max(1u,ex);
    let shift=e-max(1u,ey);
    let mx=((x&0x7fffffu)|select(0u,0x800000u,ex!=0u))<<3u;
    let my=((y&0x7fffffu)|select(0u,0x800000u,ey!=0u))<<3u;
    let d=min(shift,31u);
    let aligned=(my>>d) | u32((my&((1u<<d)-1u))!=0u);
    var sum=mx+aligned;
    if ((x^y)&0x80000000u)!=0u {
        sum=mx-aligned;
        if sum==0u {return 0u;}
        let back=min(countLeadingZeros(sum)-5u,e-1u);
        sum=sum<<back;
        e-=back;
    } else if sum>=0x8000000u {
        sum=(sum>>1u)|(sum&1u);
        e+=1u;
    }
    if e>=255u {return sign|0x7f800000u;}
    let rounded=(sum+3u+((sum>>3u)&1u))>>3u;
    return sign|(((e-1u)<<23u)+rounded);
}

